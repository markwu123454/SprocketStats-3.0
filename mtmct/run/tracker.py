"""Frame-to-frame robot tracking: link per-frame robot dots into tracks.

Closest-first association with one hard rule: a track never jumps. After missed frames
it may only pick its robot back up near where it was expected (Tracker explains where
that is); a dot farther away starts a new track. A jump would carry one robot's identity onto another, while a
broken track is only two pieces that ocr's naming step can still join (bridge/stitch).

Cutting tracks after association is split_tracks.py; naming them is ocr's job
(ocr/run/assign_teams.py). This file only ever sees dots.
"""

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

# The gates below are pixels per frame at this rate (MAX_MISSES = 20 is 2 s). Feed the
# tracker frames at another rate and they all need retuning.
FPS = 10.0

# Every distance in px here and in the modules that import px() is for 1080p video.
# set_resolution() scales them to the video being processed (720p broadcasts are common).
REF_HEIGHT = 1080
_scale = 1.0


def set_resolution(frame_h: int) -> None:
    global _scale
    _scale = frame_h / REF_HEIGHT


def px(v: float) -> float:
    """A 1080p pixel distance at the current video's resolution."""
    return v * _scale


MIN_TRACK_LEN = 5         # shorter tracks are spotter noise
GATE_PX = 70              # max move between consecutive frames (px)
REACQUIRE_DIST = 100      # after missed frames, a dot farther than this from where the track
                          # was lost is a new track, never a jump
OLD_GATE_PER_MISS = 35    # the old gate's growth per missed frame; only used to spot would-be jumps
OTHER_ALLIANCE_PENALTY = 30  # px added to the matching cost when colours disagree
MAX_MISSES = 20           # frames a track can go unseen and still be picked back up (2 s)
MOTION = 1.0              # 1: expect a track where its recent motion carries it; 0: where it
                          # was last seen (the old tracker). Gates are measured from there.
STOP_GUESS = 1            # 1: also accept a robot where it was last seen (it may have stopped)
BEHIND_DIST = 100         # a track lost this close to another dot may be behind that robot
VEL_FRAMES = 5            # frames of recent motion averaged into a track's velocity (0.5 s)
MAX_COAST_PX = 150        # a hidden robot is expected at most this far from where it was lost
DUP_DIST = 90             # two dots closer than this (px) may be the same robot
STITCH_GAP = 10           # frames around one piece's end and the next one's start that count
                          # as a hand-over (ambiguity cuts in split_tracks, stitching in naming)


@dataclass
class Track:
    id: int
    first: int
    last: int = -1
    x: float = 0.0
    y: float = 0.0
    closed: bool = False
    behind: bool = False  # vanished next to another robot's dot: maybe hidden behind it
    votes: Counter = field(default_factory=Counter)
    points: dict = field(default_factory=dict)  # frame index -> (x, y, alliance the spotter saw)

    def add(self, i, x, y, side):
        self.x, self.y, self.last, self.behind = x, y, i, False
        self.votes[side] += 1
        self.points[i] = (x, y, side)

    def alliance(self) -> tuple[str, float]:
        side, n = self.votes.most_common(1)[0]
        return side, n / sum(self.votes.values())

    def seconds(self) -> float:
        return (self.last - self.first + 1) / FPS

    def velocity(self) -> tuple[float, float]:
        """px per frame over the last VEL_FRAMES frames; (0, 0) without two recent dots."""
        ref = None
        for i in reversed(self.points):
            if i < self.last - VEL_FRAMES:
                break
            if i < self.last:
                ref = i
        if ref is None:
            return 0.0, 0.0
        x0, y0, _ = self.points[ref]
        return (self.x - x0) / (self.last - ref), (self.y - y0) / (self.last - ref)

    def predict(self, i, still=False) -> tuple[float, float]:
        """Where the robot should be at frame i: carried on by its recent motion, by at
        most MAX_COAST_PX, since a hidden robot can stop or turn. still: where it was last
        seen (see Tracker.update)."""
        if still:
            return self.x, self.y
        vx, vy = self.velocity()
        dx, dy = vx * (i - self.last) * MOTION, vy * (i - self.last) * MOTION
        travel = math.hypot(dx, dy)
        if travel > px(MAX_COAST_PX):
            dx, dy = dx * px(MAX_COAST_PX) / travel, dy * px(MAX_COAST_PX) / travel
        return self.x + dx, self.y + dy


class Tracker:
    """Associates spotter dots across frames into tracks, without jumps.

    Each track has two guesses for where its robot is now: carried on by its recent motion
    (predict), or stopped where it was last seen; a dot is judged by the nearer. Two robots
    crossing each keep heading the way they were going, so neither takes the other's dot;
    two that collide and stop are each found where they stopped; a robot hidden for a
    moment is picked up where it comes out. Pairs are made closest first (greedy): an
    all-at-once optimal (Hungarian) pairing was tried and swapped more, as it forces a
    track onto some dot rather than let it miss a frame.

    Measured on simulated crossings, overtakes, collisions and hidden robots, after
    split_ambiguous (what naming sees), vs. the old "where it was last seen" alone:
    swaps -50%, breaks -24%, hidden-robot breaks 215 -> 3; collisions with a bounce-back
    6 -> 17 swaps (the one case that got worse).
    """

    def __init__(self):
        self.tracks: dict[int, Track] = {}
        self._next = 0
        self.jump_splits = 0

    def new_track(self, i) -> Track:
        t = Track(self._next, i)
        self._next += 1
        self.tracks[t.id] = t
        return t

    def update(self, i, dots):
        active = [t for t in self.tracks.values() if not t.closed and i - t.last <= MAX_MISSES]
        pairs = []
        for t in active:
            # Seen last frame: normal motion gate. After missed frames: the robot has to
            # reappear near where it was expected.
            gate = px(GATE_PX) if i - t.last == 1 else px(REACQUIRE_DIST)
            side = t.alliance()[0]
            # A robot that went behind another (its dot vanished next to the other's) may be
            # crossing it or bouncing off it, and positions can't tell which: it is expected
            # where it went in, and split_ambiguous cuts the track if that guess matters.
            ex, ey = t.predict(i, still=t.behind)
            for k, (x, y, cls, _) in enumerate(dots):
                # Two guesses -- kept moving, or stopped -- and the dot is judged by the
                # nearer. Robots stop dead when they collide: with only the moving guess, two
                # that stop 40 px apart are each expected past the other, and swap.
                d = math.hypot(x - ex, y - ey)
                if STOP_GUESS:
                    d = min(d, math.hypot(x - t.x, y - t.y))
                if d <= gate:
                    pairs.append((d + (px(OTHER_ALLIANCE_PENALTY) if cls != side else 0), t.id, k))
        used_t, used_d, out = set(), set(), []
        for _, tid, k in sorted(pairs):
            if tid in used_t or k in used_d:
                continue
            used_t.add(tid)
            used_d.add(k)
            x, y, cls, _ = dots[k]
            self.tracks[tid].add(i, x, y, cls)
            out.append((tid, dots[k]))

        for t in active:
            if t.id not in used_t and i - t.last == 1:  # just lost: alone, or behind a robot?
                t.behind = any(math.hypot(x - t.x, y - t.y) <= px(BEHIND_DIST) for x, y, _, _ in dots)

        for k, (x, y, cls, _) in enumerate(dots):
            if k in used_d:
                continue
            # A coasting track that the old, ever-growing gate would have let jump onto this
            # dot is ended instead, so its identity can't carry over to another robot.
            jumpers = [(math.hypot(x - t.x, y - t.y), t.id) for t in active
                       if t.id not in used_t and not t.closed and i - t.last > 1
                       and px(REACQUIRE_DIST) < math.hypot(x - t.x, y - t.y)
                       <= px(GATE_PX) + px(OLD_GATE_PER_MISS) * (i - t.last - 1)]
            if jumpers:
                self.tracks[min(jumpers)[1]].closed = True
                self.jump_splits += 1
            t = self.new_track(i)
            t.add(i, x, y, cls)
            out.append((t.id, dots[k]))
        return out

    def cut(self, track: Track, frame: int) -> Track:
        """Move `track`'s points from `frame` on into a new track and return it."""
        tail = self.new_track(frame)
        for i in sorted(k for k in track.points if k >= frame):
            x, y, side = track.points.pop(i)
            tail.add(i, x, y, side)
        track.last = max(track.points)
        track.votes = Counter(p[2] for p in track.points.values())
        tail.closed = track.closed
        track.closed = True
        return tail



def cut_track(track: Track, frame: int, new_id: int) -> Track:
    """Move `track`'s points from `frame` on into a new track with id `new_id`."""
    tail = Track(new_id, frame)
    for i in sorted(k for k in track.points if k >= frame):
        x, y, side = track.points.pop(i)
        tail.add(i, x, y, side)
    track.last = max(track.points)
    track.votes = Counter(p[2] for p in track.points.values())
    return tail


def frames_index(tracks):
    """frame index -> [(track id, x, y)]"""
    per_frame = defaultdict(list)
    for t in tracks.values():
        for i, (x, y, _) in t.points.items():
            per_frame[i].append((t.id, x, y))
    return per_frame
