"""Tests for naming tracks. Each test pins down a failure seen on real matches.

Run from the repo root:
    .venv\\Scripts\\python -m unittest ocr.debug.test_assign_teams
"""

import unittest

from mtmct.run.tracker import Track
from ocr.debug.probe_bumper_reads import match_team
from ocr.run.assign_teams import assign_teams, mark_noise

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


class MatchTeam(unittest.TestCase):
    def test_fuzzy_match(self):
        teams = ["1071", "8013", "9729", "1735", "5347", "10393"]
        self.assertEqual(match_team("534", teams), "5347")     # dropped digit
        self.assertEqual(match_team("10309", teams), None)     # two edits away
        self.assertEqual(match_team("17", teams), None)        # too short to trust


class Naming(unittest.TestCase):
    def base(self):
        """Two red robots named by reads and visible all along, far from the action."""
        tracks = {1: track(1, "red", range(0, 101), (900, 500)),
                  2: track(2, "red", range(0, 101), (900, 300)),
                  3: track(3, "red", range(0, 41), (100, 100))}
        reads = [read(1, 0, "2222"), read(2, 0, "3333"), read(3, 0, "1111")]
        return tracks, reads

    def test_elimination_names_the_last_team(self):
        tracks, reads = self.base()
        # 200 px from where 1111's track ended: too far to be its continuation (that would
        # be named from 1111's reads instead), near enough for 1111's robot to have driven.
        tracks[4] = track(4, "red", range(45, 101), (300, 100))
        labels = assign_teams(tracks, reads, TEAMS, ALLIANCE_OF)
        self.assertEqual(labels[4][:2], ("1111", "elim"))

    def test_elimination_skips_a_flickering_dot(self):
        # 2026milak_qm73 130 s: a camera operator's dot, 14 dots over 3.0 s, was named 3875.
        tracks, reads = self.base()
        tracks[4] = track(4, "red", list(range(60, 86, 2)) + [89], (400, 100))   # too far to stitch
        self.assertNotIn(4, assign_teams(tracks, reads, TEAMS, ALLIANCE_OF))

    def test_elimination_keeps_a_patchy_real_robot(self):
        # 2026milak_qm73 110 s: 9215 along the far wall, 31 dots over 4.9 s, named correctly.
        tracks, reads = self.base()
        tracks[4] = track(4, "red", sorted(set(range(60, 81)) | set(range(83, 108, 3)) | {108}), (400, 100))
        self.assertEqual(assign_teams(tracks, reads, TEAMS, ALLIANCE_OF)[4][:2], ("1111", "elim"))

    def test_elimination_needs_a_believable_drive(self):
        # qm18 171 s: a dot on a person behind the glass was named 5962 by elimination.
        tracks, reads = self.base()
        tracks[4] = track(4, "red", range(45, 101), (1800, 100))  # 1700 px in 0.5 s
        labels = assign_teams(tracks, reads, TEAMS, ALLIANCE_OF)
        self.assertNotIn(4, labels)

    def test_stitch_continues_a_restarted_track(self):
        # qm52 171 s: 5347's track restarted 74 px away with no reads.
        tracks, reads = self.base()
        tracks[4] = track(4, "red", range(41, 51), (120, 100))
        self.assertEqual(assign_teams(tracks, reads, TEAMS, ALLIANCE_OF)[4][:2], ("1111", "stitch"))

    def test_no_stitch_when_a_hidden_rival_is_near(self):
        tracks, reads = self.base()
        tracks[4] = track(4, "red", range(41, 51), (120, 100))
        tracks[5] = track(5, "red", range(34, 39), (160, 100))     # hidden at the hand-over
        reads.append(read(5, 34, "2222", per_char=-0.5))
        self.assertNotEqual(assign_teams(tracks, reads, TEAMS, ALLIANCE_OF).get(4, ("",))[0], "1111")

    def test_stitch_when_the_rival_is_visibly_elsewhere(self):
        tracks, reads = self.base()
        tracks[4] = track(4, "red", range(41, 51), (120, 100))
        tracks[5] = track(5, "red", range(34, 47), (230, 100))     # seen 110 px away at frame 41
        reads.append(read(5, 34, "2222", per_char=-0.5))
        self.assertEqual(assign_teams(tracks, reads, TEAMS, ALLIANCE_OF)[4][0], "1111")

    def test_weak_reads_on_a_broken_track_add_up(self):
        # A robot read at the start gets carried across track breaks by stitching; one that
        # wasn't never got a seed. Three pieces each with a read leaning 1111 by a factor of
        # e (below MIN_MARGIN alone) are one robot: together they name it.
        tracks = {1: track(1, "red", range(0, 21), (100, 100)),
                  2: track(2, "red", range(23, 41), (105, 100)),
                  3: track(3, "red", range(43, 61), (110, 100))}
        lp = [-3.0, -4.0, -6.0, -20.0, -20.0, -20.0]
        reads = [dict(track=t, frame=f, team="1111", per_char=-0.75, logp=lp)
                 for t, f in ((1, 10), (2, 30), (3, 50))]
        labels = assign_teams(tracks, reads, TEAMS, ALLIANCE_OF)
        self.assertEqual({tid: lab[0] for tid, lab in labels.items()}, {1: "1111", 2: "1111", 3: "1111"})

    def test_reads_in_one_bin_count_once(self):
        # Two weak reads 0.2 s apart are one glimpse: they must not add up past MIN_MARGIN.
        tracks = {1: track(1, "red", range(0, 41), (100, 100))}
        lp = [-3.0, -4.2, -9.0, -20.0, -20.0, -20.0]
        reads = [dict(track=1, frame=f, team="1111", per_char=-0.75, logp=lp) for f in (10, 12)]
        self.assertNotIn(1, assign_teams(tracks, reads, TEAMS, ALLIANCE_OF))
        reads.append(dict(track=1, frame=30, team="1111", per_char=-0.75, logp=lp))  # a new glimpse
        self.assertEqual(assign_teams(tracks, reads, TEAMS, ALLIANCE_OF)[1][0], "1111")

    def test_conflicting_pieces_do_not_pool(self):
        tracks = {1: track(1, "red", range(0, 21), (100, 100)),
                  2: track(2, "red", range(23, 41), (105, 100))}
        reads = [read(1, 10, "1111"), read(2, 30, "2222")]
        labels = assign_teams(tracks, reads, TEAMS, ALLIANCE_OF)
        self.assertEqual((labels[1][0], labels[2][0]), ("1111", "2222"))

    def test_last_free_team_needs_decisive_reads(self):
        # The last free team of an alliance used to count as an infinite read margin, so a
        # spotter dot with one vague read could take it first -- and then the real robot,
        # read clearly, found its own team "taken" and stayed unnamed all match.
        tracks, reads = self.base()
        tracks[3] = track(3, "red", range(0, 31), (500, 500))    # junk dot, id sorts first
        tracks[4] = track(4, "red", range(0, 101), (100, 100))   # the real 1111 robot
        reads = [read(1, 0, "2222"), read(1, 5, "2222"), read(2, 0, "3333"), read(2, 5, "3333"),
                 read(4, 50, "1111", per_char=-0.5),
                 dict(track=3, frame=10, team="1111", per_char=-0.9,
                      logp=[-3.6, -4.0, -4.5, -20.0, -20.0, -20.0])]
        labels = assign_teams(tracks, reads, TEAMS, ALLIANCE_OF)
        self.assertEqual(labels[4][:2], ("1111", "read"))
        self.assertNotIn(3, labels)

    def test_naming_repeats_until_nothing_changes(self):
        # A stitch (step 4) places 2222 next to a lone unread track, which makes that track
        # nameable by elimination (step 2) -- but step 2 had already run.
        tracks = {1: track(1, "red", range(0, 101), (900, 500)),    # 3333, read
                  2: track(2, "red", range(0, 51), (900, 300)),     # unread -> elim 2222
                  3: track(3, "red", range(0, 51), (100, 100)),     # 1111, read, then lost
                  4: track(4, "red", range(52, 101), (905, 300)),   # 2222's robot again -> stitch
                  5: track(5, "red", range(70, 101), (100, 105))}   # 1111's robot, 2 s later
        reads = [read(1, 0, "3333"), read(3, 0, "1111")]
        labels = assign_teams(tracks, reads, TEAMS, ALLIANCE_OF)
        self.assertEqual(labels[4][0], "2222")
        self.assertEqual(labels[5][:2], ("1111", "elim"))

    def test_fourth_robot_of_an_alliance_is_noise(self):
        tracks, reads = self.base()
        tracks[3] = track(3, "red", range(0, 101), (100, 100))
        tracks[4] = track(4, "red", range(10, 31), (500, 500))
        labels = assign_teams(tracks, reads, TEAMS, ALLIANCE_OF)
        self.assertIn(4, mark_noise(tracks, reads, labels, ALLIANCE_OF))

    def test_track_with_a_read_is_never_noise(self):
        tracks, reads = self.base()
        tracks[3] = track(3, "red", range(0, 101), (100, 100))
        tracks[4] = track(4, "red", range(10, 31), (500, 500))
        reads.append(read(4, 10, "1111", per_char=-0.9))
        labels = assign_teams(tracks, reads, TEAMS, ALLIANCE_OF)
        self.assertNotIn(4, mark_noise(tracks, reads, labels, ALLIANCE_OF))
