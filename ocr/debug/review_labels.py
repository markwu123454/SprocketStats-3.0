"""Rank the weakest team labels in saved runs: where naming is least sure or gave up.

Reads mtmct/data/tracks/<match_key>.json (written by mtmct/run/track_robots.py) -- no video,
no models. Re-run `python -m mtmct.run.track_robots --relabel <match_key>` first to apply the current naming rules.

    .venv\\Scripts\\python -m ocr.debug.review_labels                 # every saved run, worst first
    .venv\\Scripts\\python -m ocr.debug.review_labels 2026mabil_qm46  # just these

Per match, worst-covered team first:
  labelled   share of the match's frames in which the team's robot carries its label
  read/inf   of that, how much came from its own bumper reads vs inference (elim/bridge/stitch)
  first      when it was first labelled -- a late first label is the "gave up early" pattern
  gap        its longest unlabelled stretch after that
  weakest    smallest read margin among its pieces (log-evidence lead; MIN_MARGIN = 2.0)
Then the longest unnamed tracks (and what their reads leaned toward), and reads that
disagree with their track's final label.
"""

import json
import sys
from collections import defaultdict

from mtmct.run.track_robots import OUT_DIR, SPOT_FPS, _ranges
from ocr.run.assign_teams import MIN_MARGIN

TOP_UNNAMED = 8


def load(key):
    d = json.loads((OUT_DIR / f"{key}.json").read_text())
    d["key"] = key
    return d


def team_rows(d):
    teams = d["teams"]["red"] + d["teams"]["blue"]
    labels = {int(k): v for k, v in d["labels"].items()}
    n = max(1, d["stats"].get("n_frames") or 1 + max(t["last"] for t in d["tracks"].values()))
    frames, read_frames, margins, n_reads = defaultdict(set), defaultdict(set), defaultdict(list), defaultdict(int)
    for tid, t in d["tracks"].items():
        lab = labels.get(int(tid))
        if lab is None:
            continue
        fs = {int(i) for i in t["xy"]}
        frames[lab[0]] |= fs
        if lab[1] == "read":
            read_frames[lab[0]] |= fs
            margins[lab[0]].append(lab[2])
    for r in d["reads"]:
        lab = labels.get(r["track"])
        if lab is not None:
            n_reads[lab[0]] += 1
    rows = []
    for team in teams:
        fs = sorted(frames[team])
        first = fs[0] / SPOT_FPS if fs else None
        spans = _ranges(fs)
        gap = max((b[0] - a[1] for a, b in zip(spans, spans[1:])), default=0) / SPOT_FPS
        rows.append(dict(team=team, side="red" if team in d["teams"]["red"] else "blue",
                         labelled=len(fs) / n, read=len(read_frames[team]) / n, first=first,
                         gap=gap, weakest=min(margins[team], default=None), reads=n_reads[team]))
    return sorted(rows, key=lambda r: r["labelled"])


def unnamed(d):
    teams = d["teams"]["red"] + d["teams"]["blue"]
    labels, noise = {int(k) for k in d["labels"]}, set(d["noise"])
    by_track = defaultdict(list)
    for r in d["reads"]:
        by_track[r["track"]].append(r)
    out = []
    for tid, t in d["tracks"].items():
        tid = int(tid)
        if tid in labels or tid in noise:
            continue
        rs = by_track[tid]
        lean = ""
        if rs:
            total = [sum(r["logp"][j] for r in rs) for j in range(len(teams))]
            order = sorted(range(len(teams)), key=lambda j: -total[j])
            lean = (f"reads lean {teams[order[0]]} over {teams[order[1]]} "
                    f"by {total[order[0]] - total[order[1]]:.1f}")
        out.append((t["points"], tid, t, len(rs), lean))
    return sorted(out, reverse=True)[:TOP_UNNAMED]


def report(d):
    rows = team_rows(d)
    worst = rows[0]["labelled"] if rows else 0
    print(f"\n{d['key']}  (worst team labelled {worst:.0%} of frames)")
    print(f"  {'team':>6} {'side':>4} {'labelled':>8} {'read':>5} {'inf':>5} {'first':>6} "
          f"{'gap':>6} {'weakest':>8} {'reads':>5}")
    for r in rows:
        first = f"{r['first']:5.1f}s" if r["first"] is not None else "never"
        weak = "-" if r["weakest"] is None else f"{r['weakest']:.1f}" + (" !" if r["weakest"] < MIN_MARGIN + 1 else "")
        print(f"  {r['team']:>6} {r['side']:>4} {r['labelled']:8.0%} {r['read']:5.0%} "
              f"{r['labelled'] - r['read']:5.0%} {first:>6} {r['gap']:5.1f}s {weak:>8} {r['reads']:>5}")
    rest = unnamed(d)
    if rest:
        print("  longest unnamed tracks:")
        for n_points, tid, t, n_reads, lean in rest:
            print(f"    T{tid:<4} {t['alliance']:>4} {t['first'] / SPOT_FPS:6.1f}-{t['last'] / SPOT_FPS:6.1f}s "
                  f"{n_points:4} dots, {n_reads:3} reads  {lean}")
    labels = {int(k): v for k, v in d["labels"].items()}
    disagree = [r for r in d["reads"] if r["track"] in labels and r["team"] != labels[r["track"]][0]
                and r["per_char"] > -0.5]
    if disagree:
        print(f"  confident reads (per_char > -0.5) disagreeing with their track's label: {len(disagree)}")
        for r in sorted(disagree, key=lambda r: r["frame"])[:10]:
            print(f"    t={r['frame'] / SPOT_FPS:6.1f}s T{r['track']:<4} labelled {labels[r['track']][0]:>5}, "
                  f"read {r['text']!r} -> {r['team']} ({r['per_char']:.2f})")
    return worst


def main():
    keys = sys.argv[1:] or sorted(p.stem for p in OUT_DIR.glob("*.json"))
    if not keys:
        sys.exit(f"No saved runs in {OUT_DIR}. Run mtmct/run/track_robots.py first.")
    runs = sorted((load(k) for k in keys), key=lambda d: min((r["labelled"] for r in team_rows(d)), default=0))
    for d in runs:
        report(d)


if __name__ == "__main__":
    main()
