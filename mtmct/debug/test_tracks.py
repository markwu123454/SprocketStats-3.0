"""Tests for tracking and cutting tracks. Each test pins down a failure seen on real matches.

Run from the repo root:
    .venv\\Scripts\\python -m unittest mtmct.debug.test_tracks
"""

import unittest

import numpy as np

from mtmct.debug.render_tracks import draw_tag
from mtmct.run import tracker
from mtmct.run.split_tracks import split_ambiguous, split_by_reads
from mtmct.run.track_robots import battery_problem, retrack, training_crops
from mtmct.run.tracker import px, set_resolution, Track, Tracker
from ocr.run import read_bumpers
from ocr.run.read_bumpers import crop_enlarge, is_confident, read_bin

RED, BLUE = ["1111", "2222", "3333"], ["4444", "5555", "6666"]
TEAMS = RED + BLUE
ALLIANCE_OF = {t: "red" for t in RED} | {t: "blue" for t in BLUE}


def track(tid, side, frames, xy):
    """A track seen at `frames`, at a fixed point or at xy(frame)."""
    t = Track(tid, frames[0])
    for i in frames:
        x, y = xy(i) if callable(xy) else xy
        t.add(i, x, y, side)
    return t


def read(tid, frame, team, per_char=-0.05):
    logp = [-20.0] * len(TEAMS)
    logp[TEAMS.index(team)] = per_char * len(team)
    return dict(track=tid, frame=frame, team=team, per_char=per_char, logp=logp)


class Tracking(unittest.TestCase):
    def test_follows_normal_motion(self):
        tr = Tracker()
        tr.update(0, [(100, 100, "red", 0.9)])
        tr.update(1, [(150, 100, "red", 0.9)])
        self.assertEqual(len(tr.tracks), 1)

    def test_never_jumps_after_missed_frames(self):
        # qm46 47.6 s: a track lost 5347 and jumped 256 px onto 1735.
        tr = Tracker()
        tr.update(0, [(100, 100, "red", 0.9)])
        tr.update(4, [(250, 100, "red", 0.9)])   # 150 px away after 3 missed frames
        self.assertEqual(len(tr.tracks), 2)
        self.assertEqual(list(tr.tracks[0].points), [0])
        self.assertTrue(tr.tracks[0].closed)     # the would-be jump ends the old track

    def test_confident_reads_split_a_track(self):
        tr = Tracker()
        tr.tracks[0] = track(0, "red", range(0, 41), (100, 100))
        tr._next = 1
        reads = [read(0, f, "1111") for f in (0, 5, 10)] + [read(0, f, "2222") for f in (20, 25)]
        self.assertEqual(split_by_reads(tr, reads, is_confident, read_bin), 1)
        self.assertEqual(max(tr.tracks[0].points), 19)
        self.assertEqual({r["track"] for r in reads if r["team"] == "2222"}, {1})

    def test_one_stray_read_does_not_split(self):
        tr = Tracker()
        tr.tracks[0] = track(0, "red", range(0, 41), (100, 100))
        tr._next = 1
        reads = [read(0, f, "1111") for f in (0, 5, 15, 20)] + [read(0, 10, "2222")]
        self.assertEqual(split_by_reads(tr, reads, is_confident, read_bin), 0)

    def test_back_to_back_misreads_do_not_split(self):
        # At 5 fps, one misread seen in frames 20 and 22 is the same glimpse, not a run.
        tr = Tracker()
        tr.tracks[0] = track(0, "red", range(0, 41), (100, 100))
        tr._next = 1
        reads = [read(0, f, "1111") for f in (0, 5, 10)] + [read(0, f, "2222") for f in (20, 22)]
        self.assertEqual(split_by_reads(tr, reads, is_confident, read_bin), 0)

    def test_ambiguous_resume_is_cut(self):
        # qm46 71-73.5 s: two hidden blue robots traded identities under the score bar.
        tracks = {0: track(0, "red", list(range(0, 11)) + list(range(20, 30)), (110, 100)),
                  1: track(1, "red", range(14, 17), (150, 100))}
        self.assertEqual(split_ambiguous(tracks, []), 1)
        self.assertEqual(max(tracks[0].points), 10)

    def test_merge_then_split_is_cut(self):
        # 2026mimar_qm50 42 s: 7597 drove behind 9183, one dot for 2 s, then two again;
        # 9183's track took 7597's dot without missing a frame.
        tracks = {0: track(0, "red", range(0, 60), (100, 100)),
                  1: track(1, "red", range(0, 20), (130, 90)),     # vanishes into track 0
                  2: track(2, "red", range(40, 60), (110, 125))}   # emerges from it
        self.assertEqual(split_ambiguous(tracks, []), 2)
        self.assertEqual(max(tracks[0].points), 19)                # before the merge
        self.assertEqual(sorted(tracks[3].points)[::19], [20, 39])  # the merged dot alone

    def test_merge_then_track_ends_cuts_off_the_merged_dot(self):
        # 2026mimar_qm50 81-83 s: 9183 merged into 7597's dot, which then sat on 9183's
        # bumper; the track ended and both robots restarted as new tracks.
        tracks = {0: track(0, "red", range(0, 40), (100, 100)),
                  1: track(1, "red", range(0, 20), (130, 90)),
                  2: track(2, "red", range(41, 60), (90, 110)),
                  3: track(3, "red", range(42, 60), (140, 120))}
        self.assertEqual(split_ambiguous(tracks, []), 1)
        self.assertEqual(max(tracks[0].points), 19)

    def test_robot_driving_past_without_merging_is_not_cut(self):
        tracks = {0: track(0, "red", range(0, 60), (100, 100)),
                  2: track(2, "red", range(40, 60), (110, 125))}   # appears, nothing vanished
        self.assertEqual(split_ambiguous(tracks, []), 0)

    def test_resume_far_from_other_alliance_is_not_cut(self):
        tracks = {0: track(0, "red", list(range(0, 11)) + list(range(20, 30)), (110, 100)),
                  1: track(1, "blue", range(14, 17), (150, 100))}
        self.assertEqual(split_ambiguous(tracks, []), 0)


def follow(paths, frames, hidden=()):
    """Run the tracker on robots moving along paths [f(frame) -> (x, y)]; hidden: frames
    with no dot for robot 0. Returns, per robot, the track ids it was given."""
    tr, ids = Tracker(), [[] for _ in paths]
    for i in frames:
        shown = [r for r in range(len(paths)) if not (r == 0 and i in hidden)]
        dots = [(*paths[r](i), "red", 0.9) for r in shown]
        for tid, dot in tr.update(i, dots):
            ids[shown[dots.index(dot)]].append(tid)
    return [sorted(set(x), key=x.index) for x in ids]


class Motion(unittest.TestCase):
    """The tracker expects a robot where its motion carries it, or where it stopped.
    Each case also checks that the old tracker (MOTION=0, STOP_GUESS=0) got it wrong."""

    def both(self, *args, **kw):
        old = (tracker.MOTION, tracker.STOP_GUESS)
        try:
            tracker.MOTION, tracker.STOP_GUESS = 0, 0
            before = follow(*args, **kw)
        finally:
            tracker.MOTION, tracker.STOP_GUESS = old
        return before, follow(*args, **kw)

    def test_robots_passing_close_keep_their_tracks(self):
        # Head-on at 35 px/frame each, 30 px apart sideways: at frame 11 each robot's new
        # dot is 30 px from the other's last position, 35 from its own.
        paths = [lambda f: (100 + 35 * f, 300), lambda f: (835 - 35 * f, 330)]
        before, after = self.both(paths, range(20))
        self.assertNotEqual(before, [[0], [1]])   # old: swapped
        self.assertEqual(after, [[0], [1]])

    def test_robots_that_collide_and_stop_keep_their_tracks(self):
        # Moving 32 px/frame, they stop 40 px apart: the moving guess alone would expect
        # each past the other.
        paths = [lambda f: (100 + 32 * min(f, 12), 300), lambda f: (524 + 32 * (12 - min(f, 12)), 320)]
        old = tracker.STOP_GUESS
        try:
            tracker.STOP_GUESS = 0
            moving_only = follow(paths, range(25))
        finally:
            tracker.STOP_GUESS = old
        self.assertNotEqual(moving_only, [[0], [1]])
        self.assertEqual(follow(paths, range(25)), [[0], [1]])

    def test_hidden_robot_is_picked_up_where_it_comes_out(self):
        # 25 px/frame, unseen for 6 frames: comes out 175 px on, beyond REACQUIRE_DIST of
        # where it was lost.
        before, after = self.both([lambda f: (100 + 25 * f, 300)], range(30), hidden=range(10, 16))
        self.assertEqual(len(before[0]), 2)       # old: a new track
        self.assertEqual(after, [[0]])

    def test_hidden_robot_is_not_expected_farther_than_max_coast(self):
        t = track(0, "red", range(0, 10), lambda f: (100 + 40 * f, 300))
        x, _ = t.predict(9 + 15)
        self.assertAlmostEqual(x - t.x, px(tracker.MAX_COAST_PX))

    def test_robot_lost_behind_another_is_expected_where_it_went_in(self):
        tr = Tracker()
        for i in range(10):
            tr.update(i, [(100 + 30 * i, 300, "red", 0.9), (600, 300, "red", 0.9)])
        tr.update(10, [(600, 300, "red", 0.9)])   # robot 0 (at 370) vanished, nothing near
        self.assertFalse(tr.tracks[0].behind)
        tr = Tracker()
        for i in range(10):
            tr.update(i, [(100 + 30 * i, 300, "red", 0.9), (420, 300, "red", 0.9)])
        tr.update(10, [(420, 300, "red", 0.9)])   # vanished 50 px from robot 1's dot
        self.assertTrue(tr.tracks[0].behind)
        self.assertEqual(tr.tracks[0].predict(12, still=True), (370, 300))

    def test_parked_robot_is_unaffected(self):
        self.assertEqual(follow([lambda f: (300, 300)], range(20)), [[0]])


class Retrack(unittest.TestCase):
    def test_saved_dots_rebuild_the_tracks_and_carry_the_reads(self):
        paths = [lambda f: (100 + 20 * f, 300), lambda f: (900, 300 + 10 * f)]
        dots = {str(i): [[*p(i), "red", 0.9] for p in paths] for i in range(20)}
        # As saved by an old run whose tracker gave the robots ids 7 and 9.
        saved = {"7": {"xy": {str(i): [round(paths[0](i)[0]), 300, "red"] for i in range(20)}},
                 "9": {"xy": {str(i): [900, round(paths[1](i)[1]), "red"] for i in range(20)}}}
        d = dict(size=[1920, 1080], dots=dots, tracks=saved,
                 reads=[read(7, 4, "1111"), read(9, 6, "2222")])
        tracks, reads = retrack(d)
        self.assertEqual(len(tracks), 2)
        for r in reads:
            x, y, _ = tracks[r["track"]].points[r["frame"]]
            self.assertEqual((x, y), paths[0 if r["team"] == "1111" else 1](r["frame"]))


class Resolution(unittest.TestCase):
    def tearDown(self):
        set_resolution(1080)

    def test_720p_is_the_1080p_scene_scaled(self):
        # The same motion at 720p is 2/3 the pixels; it must track the same way.
        for h, step in ((1080, 60), (720, 40)):
            set_resolution(h)
            tr = Tracker()
            tr.update(0, [(100, 100, "red", 0.9)])
            tr.update(1, [(100 + step, 100, "red", 0.9)])
            self.assertEqual(len(tr.tracks), 1, h)
        set_resolution(720)
        tr = Tracker()
        tr.update(0, [(100, 100, "red", 0.9)])
        tr.update(1, [(160, 100, "red", 0.9)])   # 60 px at 720p = 90 px at 1080p: too far
        self.assertEqual(len(tr.tracks), 2)

    def test_crops_cover_the_same_scene_and_digits_end_up_the_same_size(self):
        set_resolution(720)
        self.assertAlmostEqual(px(read_bumpers.CROP_HALF) * 2 * crop_enlarge(), 2 * read_bumpers.CROP_HALF * read_bumpers.CROP_SCALE)


class TrainingCrops(unittest.TestCase):
    def test_only_reads_backed_by_a_decisive_track(self):
        reads = [dict(track=1, team="1111", crop="a.png"),    # agrees with a decisive track
                 dict(track=1, team="2222", crop="b.png"),    # disagrees with it: a misread
                 dict(track=2, team="3333", crop="c.png"),    # track named, but only just
                 dict(track=3, team="4444", crop="d.png"),    # track named by elimination
                 dict(track=1, team="1111")]                  # no crop saved
        labels = {1: ("1111", "read", 12.0), 2: ("3333", "read", 2.5), 3: ("4444", "elim", 0.0)}
        self.assertEqual(training_crops(reads, labels), [("a.png", "1111")])


class Power(unittest.TestCase):
    def check(self, battery):
        from unittest import mock
        with mock.patch("psutil.sensors_battery", return_value=battery):
            return battery_problem()

    def test_battery_guard(self):
        # A run once ended in a Windows critical-battery shutdown.
        from collections import namedtuple
        B = namedtuple("B", "percent secsleft power_plugged")
        self.assertIsNotNone(self.check(B(10, 600, False)))   # unplugged and low: stop
        self.assertIsNone(self.check(B(10, -2, True)))        # low but charging: fine
        self.assertIsNone(self.check(B(80, 3600, False)))     # unplugged, well charged: fine
        self.assertIsNone(self.check(None))                   # desktop, no battery


class Drawing(unittest.TestCase):
    def test_labels_do_not_overlap(self):
        img = np.zeros((600, 800, 3), np.uint8)
        placed = []
        draw_tag(img, 400, 300, "10063", (0, 0, 255), False, [], placed)
        draw_tag(img, 410, 315, "1768", (255, 0, 0), False, [], placed)
        (a0, b0, a1, b1), (c0, d0, c1, d1) = placed
        self.assertFalse(a0 < c1 and c0 < a1 and b0 < d1 and d0 < b1)


if __name__ == "__main__":
    unittest.main()
