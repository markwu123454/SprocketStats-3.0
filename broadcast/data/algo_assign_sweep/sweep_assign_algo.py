#!/usr/bin/env python3
"""
Archived decision record, NOT part of the pipeline -- do not import this
from anything under pipeline/.

Run on 2026-08-17 to decide 01_audio.py's --algo/--assign default before
that CLI choice (and the losing code paths) was deleted. Kept here,
runnable, so the sweep can be redone from scratch (e.g. after adding more
matches) instead of trusting the summary in 01_audio.py's module docstring
blindly. See report.json in this same directory for the last run's output,
and 01_audio.py's bottom-of-file "Tried and rejected" docs note for the
narrative conclusion.

Runs all algo x assign combinations (ncc/phat/roth x dp/anchor = 6, back
when both were still implemented) against all 8 matches with cached audio
(match1,2,4,6,7,8,9,10 -- see data/audio/), reusing precomputed scores/
candidates across the two assign modes per (match, algo) to avoid redundant
correlation work.

CAVEAT: this script calls matched_filter_scores_phat/_roth and the DP
assignment functions (solve_chain/chain_with_runner_up/
best_pair_with_runner_up/build_back_half/auto_gap_prior/
auto_duration_range/auto_lookback) on 01_audio.py, all of which were
DELETED from that file once this sweep decided they lose. Re-running this
script as-is will therefore AttributeError against the current file --
broadcast/ has never been committed to git (no history to restore from),
so to actually redo the sweep, point the `spec_from_file_location` call
below at 01_audio_pre_cleanup.py (this same directory) instead of the live
file, or reimplement whatever new candidates you want to compare.

Scoring (no new hand-labeling -- reuses ground truth already recorded in the
repo):
  1. Gap fidelity: for every adjacent pair of found slots whose gap has a
     tight, profile-confirmed "FMS-automatic, confirmed exact" prior (i.e.
     NOT the one manual auto_end->teleop_start link), compute
     |observed_gap - profile_mean| / profile_stdev. This is the primary
     signal -- available for all 8 matches, all 6 combos, ~6-7 gaps/match.
  2. Completeness: fraction of the 9 sequence slots filled.
  3. auto_start accuracy against the module docstring's hand-verified
     spot-checks (match1=5.77s, match2=5.97s, match4=~5s, match6=~6s,
     match7=~17s faint, match8=no real cue -- should NOT be confident).
  4. False-confidence rate: runs self-reporting "high" confidence whose gap
     fidelity is actually bad (max z > 5) -- confidently wrong is worse than
     honestly low-confidence.
"""
import importlib.util, json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent   # .../broadcast
OUT_DIR = pathlib.Path(__file__).resolve().parent              # this directory

spec = importlib.util.spec_from_file_location("audio01", ROOT / "pipeline" / "01_audio.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

MATCHES = ["match1", "match2", "match4", "match6", "match7", "match8", "match9", "match10"]
ALGOS = ["ncc", "phat", "roth"]
ASSIGNS = ["dp", "anchor"]

AUTO_START_GT = {
    "match1": (5.77, 1.0),
    "match2": (5.97, 1.0),
    "match4": (5.0, 1.5),
    "match6": (6.0, 1.5),
    "match7": (17.0, 3.0),   # "really faint" per docstring -- looser tolerance, not a hard requirement
}
# match8: no real cue exists (video cut before it played) -- correct behavior
# is absence or low confidence, not a confident wrong timestamp.

profile = m.load_cue_profile(2026)
sequence = profile["sequence"]
back_half_slots, gap_priors_back = m.build_back_half(profile)
front_gap_prior = m.auto_gap_prior(profile)
front_duration_range = m.auto_duration_range(profile)
lookback = m.auto_lookback(profile)
abort_file = profile.get("abort_file", "abort.wav")

needed_files = sorted({f for _, f in back_half_slots} | {"start.wav", abort_file})

score_fns = {"ncc": m.matched_filter_scores, "phat": m.matched_filter_scores_phat, "roth": m.matched_filter_scores_roth}

# ---------------------------------------------------------------------------
# Stage 1: compute scores + candidates once per (match, algo)
# ---------------------------------------------------------------------------
computed = {}
for match in MATCHES:
    wav_path = ROOT / "data" / "audio" / f"{match}.wav"
    if not wav_path.exists():
        print(f"[skip] no cached audio for {match}", file=sys.stderr)
        continue
    match_audio = m.load_wav_mono(wav_path)
    for algo in ALGOS:
        score_fn = score_fns[algo]
        scores_by_file, candidates = {}, {}
        for fname in needed_files:
            p = ROOT / "data" / "field_audio" / fname
            ref = m.load_wav_mono(p)
            scores = score_fn(match_audio, ref)
            scores_by_file[fname] = scores
            candidates[fname] = m.get_all_candidates(scores, m.SR, m.MIN_PEAK_GAP_SEC)
        computed[(match, algo)] = {"scores_by_file": scores_by_file, "candidates": candidates}
        print(f"[computed] {match} {algo}: " +
              ", ".join(f"{f}={len(candidates[f])}" for f in needed_files), file=sys.stderr)

# ---------------------------------------------------------------------------
# Stage 2: run both assign modes on each precomputed (match, algo)
# ---------------------------------------------------------------------------

def run_dp(candidates):
    back_slot_lists = [candidates.get(fname, []) for _, fname in back_half_slots]
    back = m.chain_with_runner_up(back_slot_lists, gap_priors_back)
    chain = [None] * len(sequence)
    if back["chain"] and all(c is not None for c in back["chain"]):
        chain[2:] = back["chain"]
    front = {"confidence": "low", "margin": None, "pair": None}
    if chain[2] is not None:
        window_hi = chain[2]["t_sec"]
        window_lo = max(0.0, window_hi - lookback)
        front = m.best_pair_with_runner_up(candidates.get("start.wav", []), candidates.get("end.wav", []),
                                            window_lo, window_hi, front_duration_range, front_gap_prior)
        if front["pair"]:
            chain[0], chain[1] = front["pair"]
    overall = "high" if back["confidence"] == "high" and front["confidence"] == "high" else "low"
    return {"chain": chain, "confidence": overall,
            "detail": {"back_conf": back["confidence"], "back_margin": back["margin"],
                       "front_conf": front["confidence"], "front_margin": front["margin"]}}


def run_anchor(candidates, scores_by_file):
    result = m.anchor_with_runner_up(sequence, candidates, scores_by_file, sr=m.SR, z_threshold=m.LOCAL_Z_THRESHOLD)
    return {"chain": result["chain"], "confidence": result["confidence"],
            "detail": {"found": result["found"], "n": len(sequence), "margin": result["margin"]}}


def eval_chain(chain):
    found = sum(1 for c in chain if c is not None)
    z_list = []
    for i in range(1, len(sequence)):
        g = sequence[i]["gap_from_prev"]
        if g is None or g.get("manual"):
            continue
        if chain[i - 1] is None or chain[i] is None:
            continue
        gap = chain[i]["t_sec"] - chain[i - 1]["t_sec"]
        z_list.append(abs(gap - g["mean"]) / max(g["stdev"], 1e-6))
    return {
        "found": found, "n": len(sequence),
        "mean_z": (sum(z_list) / len(z_list)) if z_list else None,
        "max_z": max(z_list) if z_list else None,
        "n_gaps": len(z_list),
        "auto_start_t": chain[0]["t_sec"] if chain[0] is not None else None,
    }


all_runs = {}  # (match, algo, assign) -> {chain, confidence, detail, eval}
for (match, algo), pre in computed.items():
    for assign in ASSIGNS:
        if assign == "dp":
            r = run_dp(pre["candidates"])
        else:
            r = run_anchor(pre["candidates"], pre["scores_by_file"])
        r["eval"] = eval_chain(r["chain"])
        all_runs[(match, algo, assign)] = r

# ---------------------------------------------------------------------------
# Stage 3: aggregate per (algo, assign) combo
# ---------------------------------------------------------------------------
report = {}
for algo in ALGOS:
    for assign in ASSIGNS:
        key = f"{algo}/{assign}"
        rows = [all_runs[(match, algo, assign)] for match in MATCHES if (match, algo, assign) in all_runs]
        total_found = sum(r["eval"]["found"] for r in rows)
        total_possible = sum(r["eval"]["n"] for r in rows)
        all_mean_z = [r["eval"]["mean_z"] for r in rows if r["eval"]["mean_z"] is not None]
        all_max_z = [r["eval"]["max_z"] for r in rows if r["eval"]["max_z"] is not None]
        n_high_conf = sum(1 for r in rows if r["confidence"] == "high")
        false_conf = sum(1 for r in rows if r["confidence"] == "high" and r["eval"]["max_z"] is not None and r["eval"]["max_z"] > 5)

        auto_start_hits, auto_start_checked = 0, 0
        auto_start_detail = {}
        for match in MATCHES:
            if match not in AUTO_START_GT or (match, algo, assign) not in all_runs:
                continue
            gt, tol = AUTO_START_GT[match]
            t = all_runs[(match, algo, assign)]["eval"]["auto_start_t"]
            auto_start_checked += 1
            hit = t is not None and abs(t - gt) <= tol
            auto_start_hits += int(hit)
            auto_start_detail[match] = {"gt": gt, "got": t, "hit": hit}

        match8_run = all_runs.get(("match8", algo, assign))
        match8_auto_start = match8_run["eval"]["auto_start_t"] if match8_run else None
        match8_conf = match8_run["confidence"] if match8_run else None
        match8_safe = match8_auto_start is None or match8_conf == "low"

        report[key] = {
            "completeness": f"{total_found}/{total_possible}",
            "completeness_frac": total_found / total_possible if total_possible else 0.0,
            "mean_z_avg": sum(all_mean_z) / len(all_mean_z) if all_mean_z else None,
            "max_z_avg": sum(all_max_z) / len(all_max_z) if all_max_z else None,
            "worst_max_z": max(all_max_z) if all_max_z else None,
            "n_high_conf": f"{n_high_conf}/{len(rows)}",
            "false_conf_count": false_conf,
            "auto_start_acc": f"{auto_start_hits}/{auto_start_checked}",
            "auto_start_detail": auto_start_detail,
            "match8_safe": match8_safe,
            "match8_auto_start": match8_auto_start,
            "match8_confidence": match8_conf,
        }

# ---------------------------------------------------------------------------
# Save raw + report
# ---------------------------------------------------------------------------
def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, list):
        return [jsonable(v) for v in x]
    return x

raw_out = {f"{match}|{algo}|{assign}": {"chain": r["chain"], "confidence": r["confidence"],
                                         "detail": r["detail"], "eval": r["eval"]}
           for (match, algo, assign), r in all_runs.items()}
(OUT_DIR / "sweep_raw.json").write_text(json.dumps(jsonable(raw_out), indent=2))
(OUT_DIR / "report.json").write_text(json.dumps(jsonable(report), indent=2))

print("\n" + "=" * 100)
print(f"{'combo':<14}{'complete':<10}{'mean_z':<10}{'max_z_avg':<12}{'worst_z':<10}{'high_conf':<12}{'false_conf':<12}{'auto_start':<12}{'m8_safe':<8}")
print("=" * 100)
for key, r in report.items():
    mean_z_s = f"{r['mean_z_avg']:.2f}" if r['mean_z_avg'] is not None else '-'
    max_z_s = f"{r['max_z_avg']:.2f}" if r['max_z_avg'] is not None else '-'
    worst_z_s = f"{r['worst_max_z']:.2f}" if r['worst_max_z'] is not None else '-'
    print(f"{key:<14}{r['completeness']:<10}{mean_z_s:<10}{max_z_s:<12}{worst_z_s:<10}"
          f"{r['n_high_conf']:<12}{r['false_conf_count']:<12}{r['auto_start_acc']:<12}{str(r['match8_safe']):<8}")
print("=" * 100)
print(f"\nraw -> {OUT_DIR / 'sweep_raw.json'}")
print(f"report -> {OUT_DIR / 'report.json'}")
