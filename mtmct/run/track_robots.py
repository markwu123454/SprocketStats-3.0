"""Track every robot through a match and name it with its team number (broadcast top view).

The end-to-end pass, one step per module:
  1. Robot spotter (hrnet/run/spotter.py): one dot per robot + alliance colour, 10 fps.
  2. Tracker (tracker.py): links dots frame to frame, so each robot becomes one track. A
     track never jumps: after missed frames it may only pick its robot back up near where
     it was lost.
  3. Bumper reads (ocr/run/read_bumpers.py), 5 fps per robot until it is read confidently,
     then 2 fps: bumper text scored against the six teams, attached to the track it was
     read on.
  4. Cutting (split_tracks.py): where confident reads switch team, and where a track could
     have swapped onto another robot of its alliance.
  5. Naming (ocr/run/assign_teams.py): each track gets a team, stays unknown, or is dropped
     as spotter noise.
This file owns the order and the saved result; each step owns its own rules. The labelled
video is a debug view of the saved result: python -m mtmct.debug.render_tracks <match_key>.

Run from the repo root:
    .venv\\Scripts\\python -m mtmct.run.track_robots [match_key ...]
    .venv\\Scripts\\python -m mtmct.run.track_robots --spotter fused [match_key ...]   # hrnet (default), yolo, fused
    .venv\\Scripts\\python -m mtmct.run.track_robots --relabel <match_key>   # redo cuts + naming from saved JSON
Writes mtmct/data/tracks/<match_key>.json (tracks, reads, names, every frame's spotter dots)
and crops/ (bumper text crops + labels for fine-tuning the reader), then prints a summary.
--relabel re-runs the tracker on the saved dots, so tracker settings changed since the run
apply too.
"""

import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from better_sampling.match_data import (MATCHES_JSON, download, match_teams, pick_matches,
                                        sample_frames, tba_session)
from broadcast.run.layouts import layout_for
from mtmct.run.split_tracks import split_ambiguous, split_by_reads
from mtmct.run.tracker import FPS as SPOT_FPS  # spotter + tracker rate; the tracker's gates assume it
from mtmct.run.tracker import DUP_DIST, MIN_TRACK_LEN, Track, Tracker, frames_index, px, set_resolution
from ocr.run.assign_teams import assign_teams, mark_noise
from ocr.run.read_bumpers import (OCR_EVERY, OCR_EVERY_UNSURE, SURE_READS, is_confident,
                                  read_bin, read_bumpers)

# The OCR and spotter models are imported where they are used, so --relabel (cuts and
# naming only, from saved results) runs without loading torch or PaddleOCR.

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "tracks"
CROPS_DIR = OUT_DIR / "crops"  # <match_key>/<crop>.png + <match_key>.txt labels per match

# Fine-tuning data: every accepted read's text crop is saved during a run. Once tracks are
# named, crops whose read agrees with a track named decisively by reads are listed with that
# team as their label, in PaddleOCR's recognition format -- free training data that includes
# the blurry crops the reader only half managed, labelled by the rest of the track's reads.
SAVE_CROPS = True
TRUST_MARGIN = 4.0        # the track's read margin needed to trust its label (2 x MIN_MARGIN)

# Power: a run keeps the GPU busy for minutes and drains a laptop battery fast (one run
# ended in a Windows critical-battery shutdown). Unplugged below this, don't start or go on.
MIN_BATTERY_PCT = 25
BATTERY_CHECK_EVERY = 50  # frames


def tracks_from_saved(d) -> dict[int, Track]:
    """Rebuild Track objects from a saved run's JSON (relabel, and the debug renderer)."""
    tracks = {}
    for tid, td in d["tracks"].items():
        t = Track(int(tid), td["first"])
        for i, (x, y, side) in sorted(td["xy"].items(), key=lambda kv: int(kv[0])):
            t.add(int(i), x, y, side)
        tracks[t.id] = t
    return tracks


def _ranges(frames, gap=int(SPOT_FPS)):
    """Sorted frame indices -> [(start, end)], joining gaps up to `gap` frames."""
    out = []
    for i in frames:
        if out and i - out[-1][1] <= gap:
            out[-1][1] = i
        else:
            out.append([i, i])
    return out


def summarize(match_key, stats, tracks, n_noise, noise_frames, reads, labels, per_frame, teams,
              alliance_of):
    n_frames = stats["n_frames"]
    robot_frames = [tid for lst in per_frame.values() for tid, _, _ in lst if tid in tracks]
    how = Counter(labels[tid][1] if tid in labels else "unknown" for tid in robot_frames)
    total = max(1, len(robot_frames))
    disagree = [r for r in reads if r["track"] in labels and r["team"] != labels[r["track"]][0]]
    double = sum(1 for lst in per_frame.values()
                 for a in range(len(lst)) for b in range(a + 1, len(lst))
                 if lst[a][0] in labels and lst[b][0] in labels
                 and labels[lst[a][0]][0] == labels[lst[b][0]][0]
                 and math.hypot(lst[a][1] - lst[b][1], lst[a][2] - lst[b][2]) > px(DUP_DIST))
    angles = Counter(r["angle"] for r in reads)

    print(f"\n{match_key} ({stats.get('spotter', 'hrnet')} spotter): {n_frames} frames @ {SPOT_FPS:g} fps, {len(tracks)} tracks "
          f"({stats.get('jump_splits', '?')} jump splits, {stats.get('read_splits', '?')} read splits, "
          f"{stats.get('ambiguity_splits', '?')} ambiguity splits), "
          f"{len(reads)} accepted reads from {stats.get('n_crops', '?')} robot crops "
          f"({stats.get('minutes', '?')} min)")
    print(f"  spotter noise dropped: {n_noise} tracks, {noise_frames} dots (second dots on a robot, "
          f"or a 4th robot of an alliance)")
    print("  reads by crop rotation: " + ", ".join(f"{a}°: {n}" for a, n in sorted(angles.items())))
    print(f"  robot-frames labelled: {(total - how['unknown']) / total:.1%} "
          f"(by bumper reads {how['read'] / total:.1%}, by elimination {how['elim'] / total:.1%}, "
          f"bridged {how['bridge'] / total:.1%}, stitched {how['stitch'] / total:.1%}, "
          f"unknown {how['unknown'] / total:.1%})")
    print(f"  frames where two robots far apart share a label: {double}")
    print(f"  reads that disagree with their track's final label: {len(disagree)} of {len(reads)}")
    for r in sorted(disagree, key=lambda r: r["frame"]):
        print(f"    t={r['frame'] / SPOT_FPS:6.1f}s track {r['track']:>3} labelled "
              f"{labels[r['track']][0]:>5}: read {r['text']!r} -> {r['team']} "
              f"(per_char {r['per_char']:.2f})")

    print("  labelled time ranges (video seconds):")
    for team in teams:
        own = sorted((t for tid, t in tracks.items() if labels.get(tid, (None,))[0] == team),
                     key=lambda t: t.first)
        frames = sorted({i for t in own for i in t.points})  # a set: duplicate dots count once
        spans = ", ".join(f"{a / SPOT_FPS:.1f}-{b / SPOT_FPS:.1f}" for a, b in _ranges(frames))
        n_reads = sum(1 for r in reads if r["track"] in labels and labels[r["track"]][0] == team)
        pieces = " ".join(f"t{t.id}:{labels[t.id][1]}" for t in own)
        print(f"    {team:>5} {alliance_of[team]:>4} {len(frames) / n_frames:4.0%} of frames, "
              f"{n_reads:3} reads | {spans or '-'} | {pieces}")
    print(f"  video: python -m mtmct.debug.render_tracks {match_key}")


def battery_problem() -> str | None:
    """A message if this is a laptop running on battery below MIN_BATTERY_PCT, else None."""
    try:
        import psutil
        b = psutil.sensors_battery()
    except Exception:
        return None  # no battery info: a desktop, or psutil missing
    if b is None or b.power_plugged or b.percent >= MIN_BATTERY_PCT:
        return None
    return (f"running on battery at {b.percent:.0f}% (minimum {MIN_BATTERY_PCT}% unplugged); "
            f"plug in the charger and run again")


def run_match(match_key, video, alliances, spotter, scorer):
    teams = alliances["red"] + alliances["blue"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    layout = layout_for(match_key)
    tracker, reads, raw = Tracker(), [], {}
    sure = defaultdict(Counter)  # tracker track id -> team -> confident reads so far
    start, n_frames, n_crops = time.perf_counter(), 0, 0
    for i, (t, frame) in enumerate(sample_frames(video, SPOT_FPS)):
        n_frames += 1
        if n_frames % BATTERY_CHECK_EVERY == 0 and (problem := battery_problem()):
            sys.exit(f"{match_key}: stopped at {t:.0f}s of video, {problem}")
        h, w = frame.shape[:2]
        if i == 0:
            set_resolution(h)
        dots = [d for d in spotter(frame) if layout.keeps(d[0], d[1], w, h)]
        raw[i] = [[round(x, 1), round(y, 1), side, round(p, 3)] for x, y, side, p in dots]
        tracked = tracker.update(i, dots)
        # Robots already read confidently stay at 2 fps (enough to catch a track swapping
        # robots); the rest are read at 5 fps until they are.
        due = {tid for tid, _ in tracked
               if i % (OCR_EVERY if max(sure[tid].values(), default=0) >= SURE_READS
                       else OCR_EVERY_UNSURE) == 0}
        if due:
            n_crops += len(due)
            for r in read_bumpers(scorer, frame, tracked, teams, layout, only=due):
                upright = r.pop("_img")
                r = {**r, "frame": i}
                if SAVE_CROPS:
                    r["crop"] = f"{match_key}/f{i:05d}_t{r['track']}.png"
                    (CROPS_DIR / r["crop"]).parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(CROPS_DIR / r["crop"]), upright)
                reads.append(r)
                if is_confident(r):
                    sure[r["track"]][r["team"]] += 1
        if n_frames % 300 == 0:
            print(f"  {match_key}: {n_frames} frames ({t:.0f}s), {len(reads)} reads", flush=True)

    read_splits = split_by_reads(tracker, reads, is_confident, read_bin)
    tracks = {tid: t for tid, t in tracker.tracks.items() if len(t.points) >= MIN_TRACK_LEN}
    reads = [r for r in reads if r["track"] in tracks]
    stats = dict(spotter=getattr(spotter, "name", type(spotter).__name__), n_crops=n_crops,
                 jump_splits=tracker.jump_splits, read_splits=read_splits,
                 minutes=round((time.perf_counter() - start) / 60, 1), n_frames=n_frames)
    finish(match_key, video, alliances, tracks, reads, stats, dots=raw)


def training_crops(reads, labels) -> list[tuple[str, str]]:
    """(crop path, team) for reads that agree with a track named decisively by reads."""
    out = []
    for r in reads:
        lab = labels.get(r["track"])
        if ("crop" in r and lab is not None and lab[1] == "read" and lab[2] >= TRUST_MARGIN
                and r["team"] == lab[0]):
            out.append((r["crop"], lab[0]))
    return sorted(out)


def write_training_crops(match_key, reads, labels):
    """crops/<match_key>.txt: "<crop path>\t<team>" per line, PaddleOCR recognition format with
    crops/ as the data dir. Concatenate the per-match files to build a training list."""
    pairs = training_crops(reads, labels)
    if pairs and (CROPS_DIR / match_key).is_dir():
        (CROPS_DIR / f"{match_key}.txt").write_text("".join(f"{c}\t{t}\n" for c, t in pairs))


def video_size(video) -> tuple[int, int]:
    cap = cv2.VideoCapture(str(video))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return w, h


def name_tracks(match_key, alliances, tracks, reads, w, h):
    """Everything between tracking and saving: cut ambiguous tracks, name them, find noise.

    Mutates `tracks` (adds the cut pieces) and the reads' track ids. Returns
    (labels, noise, number of ambiguity cuts). mtmct/debug/score_teams.py calls this to
    re-score a saved run under different settings without touching the video.
    """
    teams = alliances["red"] + alliances["blue"]
    alliance_of = {t: side for side, ts in alliances.items() for t in ts}
    layout = layout_for(match_key)
    set_resolution(h)
    # Tracks saved before the current field outline: drop those that live off the field.
    outside = {tid for tid, t in tracks.items()
               if sum(not layout.in_field(x, y, w, h) for x, y, _ in t.points.values()) > len(t.points) / 2}
    inside = {tid: t for tid, t in tracks.items() if tid not in outside}
    n_cuts = split_ambiguous(inside, reads, next_id=max(tracks) + 1)
    labels = assign_teams(inside, reads, teams, alliance_of)
    noise = mark_noise(inside, reads, labels, alliance_of) | outside
    tracks.update(inside)  # keep the pieces split_ambiguous created
    return labels, noise, n_cuts


def finish(match_key, video, alliances, tracks, reads, stats, offset=0, dots=None):
    """Cut ambiguous tracks, name them, drop spotter noise, save the result, print the summary."""
    teams = alliances["red"] + alliances["blue"]
    alliance_of = {t: side for side, ts in alliances.items() for t in ts}
    layout = layout_for(match_key)
    w, h = video_size(video)
    labels, noise, stats["ambiguity_splits"] = name_tracks(match_key, alliances, tracks, reads, w, h)
    write_training_crops(match_key, reads, labels)
    shown = {tid: t for tid, t in tracks.items() if tid not in noise}
    per_frame = frames_index(shown)

    (OUT_DIR / f"{match_key}.json").write_text(json.dumps({
        "teams": alliances,
        "layout": layout.name,
        "video": str(video),
        "size": [w, h],
        "offset": offset,
        "stats": stats,
        "labels": {str(tid): list(lab) for tid, lab in labels.items()},
        "noise": sorted(noise),
        # Every frame's spotter dots, so the tracker can be re-run with other settings
        # (retrack; mtmct/debug/score_teams.py --sweep MOTION=0,1) without the video or models.
        "dots": dots,
        "tracks": {str(tid): dict(first=t.first, last=t.last, points=len(t.points),
                                  alliance=t.alliance()[0], share=round(t.alliance()[1], 2),
                                  xy={i: [round(x), round(y), s] for i, (x, y, s) in t.points.items()})
                   for tid, t in tracks.items()},
        "reads": reads,
    }, indent=1))
    noise_frames = sum(len(tracks[tid].points) for tid in noise)
    summarize(match_key, stats, shown, len(noise), noise_frames, reads, labels, per_frame,
              teams, alliance_of)


def relabel(match_key):
    """Redo tracking (when the run saved its dots), cuts, naming and noise filtering from a
    saved run, without any models."""
    d = json.loads((OUT_DIR / f"{match_key}.json").read_text())
    tracks = tracks_from_saved(d)
    if "video" in d:
        video = Path(d["video"])
    else:
        videos = {m["match_key"]: m["videos"] for m in json.loads(MATCHES_JSON.read_text(encoding="utf-8"))}
        video = download(videos[match_key][0])
    stats = d.get("stats", {})
    offset = d.get("offset", 0)
    reads = d["reads"]
    if d.get("dots"):  # re-track too, so tracker settings changed since the run apply
        tracks, reads = retrack(d)
    finish(match_key, video, d["teams"], tracks, reads, stats, offset, dots=d.get("dots"))


def retrack(d):
    """Re-run the tracker on a saved run's spotter dots: (tracks, reads) as run_match hands
    them to finish. Each read moves to the new track holding the dot it was read at."""
    set_resolution((d.get("size") or video_size(d["video"]))[1])
    tracker = Tracker()
    for i, dots in sorted((int(k), v) for k, v in d["dots"].items()):
        tracker.update(i, [tuple(dot) for dot in dots])
    at = defaultdict(list)  # frame -> [(x, y, new track id)]
    for tid, t in tracker.tracks.items():
        for i, (x, y, _) in t.points.items():
            at[i].append((x, y, tid))
    reads = []
    for r in d["reads"]:
        old = d["tracks"].get(str(r["track"]), {}).get("xy", {}).get(str(r["frame"]))
        near = [(math.hypot(x - old[0], y - old[1]), tid) for x, y, tid in at[r["frame"]]] if old else []
        if near and min(near)[0] <= 2:  # saved positions are rounded to the pixel
            reads.append({**r, "track": min(near)[1]})
    split_by_reads(tracker, reads, is_confident, read_bin)
    tracks = {tid: t for tid, t in tracker.tracks.items() if len(t.points) >= MIN_TRACK_LEN}
    return tracks, [r for r in reads if r["track"] in tracks]


def main() -> None:
    args = sys.argv[1:]
    if args[:1] == ["--relabel"]:
        for key in args[1:]:
            relabel(key)
        return

    if problem := battery_problem():
        sys.exit(f"Not starting: {problem}")

    kind = "hrnet"
    if args[:1] == ["--spotter"]:
        if len(args) < 2:
            sys.exit("--spotter needs hrnet, yolo or fused")
        kind, args = args[1], args[2:]

    from ocr.run.team_scorer import TeamScorer
    from yolo.run.spotter import make_spotter

    keys = args or [m["match_key"] for m in pick_matches()]
    videos = {m["match_key"]: m["videos"] for m in json.loads(MATCHES_JSON.read_text(encoding="utf-8"))}
    session = tba_session()
    spotter, scorer = make_spotter(kind), TeamScorer()
    spotter.name = kind
    for key in keys:
        if not videos.get(key):
            sys.exit(f"{key}: no video listed in {MATCHES_JSON}")
        alliances = match_teams(session, key)
        print(f"{key}: red {alliances['red']}  blue {alliances['blue']}")
        run_match(key, download(videos[key][0]), alliances, spotter, scorer)


if __name__ == "__main__":
    main()
