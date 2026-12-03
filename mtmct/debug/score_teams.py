"""Score team naming against a hand-made answer key, and tune naming settings against it.

Answer key: mtmct/data/answers/<match_key>.csv with columns t,x,y,team
    t      video seconds (the time shown in the labelled video's caption)
    x, y   a dot on the robot, in video pixels (the sheet fills these in)
    team   the robot's team number, or "none" if the dot is not a robot

Make one (needs a saved run from mtmct/run/track_robots.py and its video):
    .venv\\Scripts\\python -m mtmct.debug.score_teams --sheet 2026mabil_qm46 0:150:5
  writes a still per time (here every 5 s; or list times: 20 50 90) with every dot numbered,
  and appends one row per dot to the CSV with the team left blank. Fill the team column in
  from the stills; leave a row blank to skip it. Add a row by hand for a robot with no dot.
  Rows every few seconds are what let tracking be scored: a swap or break between two
  rows of the same robot is only seen if both rows exist.

Score every match that has an answer key, or try settings:
    .venv\\Scripts\\python -m mtmct.debug.score_teams
    .venv\\Scripts\\python -m mtmct.debug.score_teams --sweep MIN_MARGIN=1,1.5,2,3,4

Scores per match: team labels (correct / wrong / unnamed / no dot) and tracking (swaps: a
track jumped onto another robot; breaks: a robot's track restarted). Naming and the cuts
of ambiguous tracks are re-run from the saved run (no OCR, no video decoding), so a sweep
is quick. Runs saved since the tracker change also keep every frame's spotter dots, so the
tracker itself is re-run too: try MOTION=0,1 (old vs new tracker), BEHIND_DIST=0,100,
GATE_PX, or AMBIG_DIST / MERGE_MAX_S for the cuts after it. A wrong label is worse than "?",
and a swap worse than a break: prefer settings with more correct and ~0 wrong and swaps.
"""

import argparse
import copy
import csv
import itertools
import json
import math
import sys
from collections import Counter, defaultdict

import cv2

from better_sampling.match_data import sample_frames
from mtmct.run import split_tracks, tracker, track_robots as tt
from mtmct.run.tracker import DUP_DIST, FPS as SPOT_FPS, px, set_resolution
from ocr.run import assign_teams, read_bumpers

ANSWERS_DIR = tt.OUT_DIR.parent / "answers"
# Modules whose numeric settings --sweep can change. A setting is set in every one that
# has it, because `from x import NAME` copies the value into the importing module.
SETTING_MODULES = (tracker, split_tracks, assign_teams, read_bumpers, tt)


def load_run(match_key):
    d = json.loads((tt.OUT_DIR / f"{match_key}.json").read_text())
    d["key"] = match_key
    return d


def frame_index(d, t):
    """Run frame index for video second t, as sample_frames() steps through the video."""
    cap = cv2.VideoCapture(d["video"])
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    step = max(1, round(fps / SPOT_FPS))
    return round(t * fps / step) - d.get("offset", 0)


def name(d):
    """Re-run tracking (runs that saved their dots) and naming on a saved run:
    (tracks, labels, noise)."""
    if d.get("dots"):
        tracks, reads = tt.retrack(d)
    else:  # older runs: their tracks as saved; only naming settings can be swept
        tracks, reads = tt.tracks_from_saved(d), copy.deepcopy(d["reads"])
    w, h = d.get("size") or tt.video_size(d["video"])
    labels, noise, _ = tt.name_tracks(d["key"], d["teams"], tracks, reads, w, h)
    return tracks, labels, noise


def judge(row, tracks, labels, noise, i):
    """One answer row -> (verdict, label given, track id or None).

    verdict: "correct" | "wrong" | "unnamed" (a dot, no team) | "missed" (no dot at all)
             | "false" (a non-robot was named) | "ok" (a non-robot left unnamed)
    """
    x, y = float(row["x"]), float(row["y"])
    near = [(math.hypot(x - t.points[i][0], y - t.points[i][1]), tid)
            for tid, t in tracks.items() if i in t.points and tid not in noise]
    near = [n for n in near if n[0] <= px(DUP_DIST)]
    tid = min(near)[1] if near else None
    got = labels.get(tid, (None,))[0] if tid is not None else None
    truth = row["team"].strip()
    if truth.lower() == "none":
        return ("false" if got else "ok"), got, tid
    if tid is None:
        return "missed", got, tid
    if got is None:
        return "unnamed", got, tid
    return ("correct" if got == truth else "wrong"), got, tid


def tracking(matched):
    """Tracking scores from answer rows matched to tracks: [(t, true team, track id)].

    swaps   a track seen on two different real robots: it jumped from one to the other
            (counted once per extra robot). The harmful ID switch -- it carries one
            robot's identity onto another.
    breaks  a robot's track changing id between answer rows: the track was lost and
            restarted. Naming can bridge a break; it cannot undo a swap.
    """
    robots_of, ids_of = defaultdict(set), defaultdict(list)
    for t, team, tid in sorted(matched):
        robots_of[tid].add(team)
        ids_of[team].append(tid)
    swaps = sum(len(r) - 1 for r in robots_of.values())
    breaks = sum(sum(1 for a, b in zip(ids, ids[1:]) if a != b) for ids in ids_of.values())
    return swaps, breaks


def score(runs, answers, verbose=True):
    total = Counter()
    for d in runs:
        tracks, labels, noise = name(d)
        c, matched = Counter(), []
        for row in answers[d["key"]]:
            t = float(row["t"])
            verdict, got, tid = judge(row, tracks, labels, noise, frame_index(d, t))
            c[verdict] += 1
            if tid is not None and row["team"].strip().lower() != "none":
                matched.append((t, row["team"].strip(), tid))
            if verbose and verdict in ("wrong", "false"):
                print(f"    {d['key']} t={t:.1f}s ({row['x']},{row['y']}): is {row['team']}, labelled {got}")
        c["swaps"], c["breaks"] = tracking(matched)
        if verbose:
            print(f"  {d['key']:<22} {summary(c)}")
        total += c
    return total


def summary(c):
    robots = max(1, sum(c[k] for k in ("correct", "wrong", "unnamed", "missed")))
    return (f"{robots:>4} robot rows: {c['correct'] / robots:6.1%} correct {c['wrong'] / robots:5.1%} wrong "
            f"{c['unnamed'] / robots:5.1%} unnamed {c['missed'] / robots:5.1%} no dot | "
            f"{c['swaps']:>2} swaps {c['breaks']:>3} breaks | {c['false']} non-robots named")


def read_answers(key):
    with open(ANSWERS_DIR / f"{key}.csv", newline="") as f:
        return [r for r in csv.DictReader(f) if r.get("team", "").strip()]


def sheet(key, times):
    """Stills with every dot numbered, plus blank answer rows for them."""
    d = load_run(key)
    tracks = tt.tracks_from_saved(d)
    w, h = d.get("size") or tt.video_size(d["video"])
    set_resolution(h)
    ANSWERS_DIR.mkdir(parents=True, exist_ok=True)
    path = ANSWERS_DIR / f"{key}.csv"
    new = not path.exists()
    with open(path, "a", newline="") as f:
        out = csv.writer(f)
        if new:
            out.writerow(["t", "x", "y", "team"])
        for t in times:
            i = frame_index(d, t)
            frame = next(itertools.islice(sample_frames(d["video"], SPOT_FPS), i + d.get("offset", 0), None))[1]
            dots = sorted((tr.points[i][0], tr.points[i][1]) for tr in tracks.values() if i in tr.points)
            for n, (x, y) in enumerate(dots, 1):
                cv2.circle(frame, (int(x), int(y)), 8, (0, 255, 255), -1)
                cv2.putText(frame, str(n), (int(x) + 10, int(y) - 10), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.putText(frame, str(n), (int(x) + 10, int(y) - 10), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (0, 255, 255), 2, cv2.LINE_AA)
                out.writerow([t, round(x), round(y), ""])
            still = ANSWERS_DIR / f"{key}_t{t:05.1f}.jpg"
            cv2.imwrite(str(still), frame)
            print(f"{still}: {len(dots)} dots, numbered in the order of the new CSV rows")
    print(f"Fill in the team column of {path} (a team number, or none if a dot is not a robot).")


def parse_times(args):
    """["20", "50"] or ["0:150:5"] (start:stop:step, stop included) -> seconds."""
    out = []
    for a in args:
        if ":" in a:
            start, stop, step = (float(v) for v in a.split(":"))
            n = int(round((stop - start) / step))
            out += [round(start + k * step, 3) for k in range(n + 1)]
        else:
            out.append(float(a))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("matches", nargs="*", help="default: every match with an answer key")
    ap.add_argument("--sheet", nargs="+", metavar=("MATCH", "T"),
                    help="make answer-key stills and rows for MATCH at video seconds T ...")
    ap.add_argument("--sweep", metavar="NAME=V1,V2,...",
                    help="re-score with a tracking/naming setting at each value, e.g. MIN_MARGIN=1,2,3")
    args = ap.parse_args()

    if args.sheet:
        key, *times = args.sheet
        if not times:
            sys.exit("--sheet needs a match key and at least one time in seconds")
        return sheet(key, parse_times(times))

    keys = args.matches or sorted(p.stem for p in ANSWERS_DIR.glob("*.csv"))
    if not keys:
        sys.exit(f"No answer keys in {ANSWERS_DIR}. Make one with --sheet (see --help).")
    runs = [load_run(k) for k in keys]
    answers = {k: read_answers(k) for k in keys}

    if not args.sweep:
        print(f"  {'all matches':<22} {summary(score(runs, answers))}")
        return
    setting, _, values = args.sweep.partition("=")
    homes = [m for m in SETTING_MODULES
             if isinstance(getattr(m, setting, None), (int, float)) and not isinstance(getattr(m, setting), bool)]
    if not homes:
        sys.exit(f"{setting} is not a numeric setting in " + ", ".join(m.__name__ for m in SETTING_MODULES))
    original = getattr(homes[0], setting)
    for v in values.split(","):
        for m in homes:
            setattr(m, setting, type(original)(float(v)))
        mark = "  (current)" if float(v) == original else ""
        print(f"  {setting}={v:<6} {summary(score(runs, answers, verbose=False))}{mark}")
    for m in homes:
        setattr(m, setting, original)


if __name__ == "__main__":
    main()
