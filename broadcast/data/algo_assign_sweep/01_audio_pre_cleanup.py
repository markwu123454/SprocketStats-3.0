#!/usr/bin/env python3
"""
ARCHIVED, NOT PART OF THE PIPELINE. Full pre-cleanup copy of
pipeline/01_audio.py, preserved here because broadcast/ has never been
committed to git (checked 2026-08-17: `git log --all -- broadcast/` is
empty) -- so unlike most refactors, there was no git history to fall back
on for the code deleted in the 2026-08-17 cleanup. This is that safety net.

Contains the --algo (ncc/phat/roth) and --assign (dp/anchor) CLI choices,
matched_filter_scores_phat/_roth, and the joint-DP assignment (solve_chain/
chain_with_runner_up/best_pair_with_runner_up/build_back_half/
auto_gap_prior/auto_duration_range/auto_lookback) -- all removed from the
live file after losing the sweep recorded in report.json (harness:
sweep_assign_algo.py in this same directory). See the live file's
module docstring and bottom-of-file "Tried and rejected" docs note for the
decision and the numbers.

Do not import this or run it against the live pipeline's data/ layout --
it's a frozen reference copy, not maintained.
---------------------------------------------------------------------------

Step 1 -- Detect match phase transitions by matching official FMS audio cues
(data/field_audio/*.wav) against a broadcast video's audio track.

Two-stage joint search (see docs note at the bottom for the reasoning
history behind this design)
-------------------------------------------------------------------------
Single-cue matched-filter scores are individually weak and noisy on real
broadcast audio (compression/EQ/crowd noise all hurt raw-waveform
correlation) -- confirmed by hand against ground-truth timestamps: a lone
top-scoring candidate is sometimes a spurious peak (match2: an intro-CG
artifact narrowly outscored the real start cue) and sometimes the real cue
just isn't in a short top-K list at all (match7: real signal ranked 6th of
8 under faint commentary). Fix: stop trusting any single cue's own score in
isolation and use the fact that this is a known, ordered SEQUENCE.

1. BACK HALF (teleop_start=resume.wav -> shift_change.wav x4 ->
   endgame_start=warning.wav -> match_end=end.wav): a joint DP finds the
   highest-total-score set of 7 candidates, one per slot, in strictly
   increasing time order, searched over EVERY detected peak for each file
   (not a truncated top-K). A random noise peak can occasionally beat a
   real cue on ONE slot's own score; it essentially never does that
   simultaneously across all 7 slots in the right relative order, so the
   winning chain's timestamps are trustworthy even when individual scores
   are weak. A runner-up chain (same DP with the winning candidates
   removed) gives a margin to flag low confidence.
2. FRONT HALF (auto_start=start.wav, auto_end=end.wav's first occurrence):
   searched only, once teleop_start is fixed by the back half, within a
   window BEFORE it (see auto_lookback()) -- collapses what would
   otherwise be a whole-track search down to a narrow one, which is what
   actually rescues a weak auto-period cue like match7's. Same
   best-pair + runner-up-margin idea as the back half, just over 2 slots
   instead of 7.

abort.wav is checked separately (single best peak, whole track) as an
anomaly signal, not part of either chain.

KNOWN GAME-YEAR DEPENDENCE: cue identities/order/whether shift_change
happens at all/every gap's timing varies by year -- ALL of that now comes
from data/cue_profiles/<year>.json (--year, default 2026), not from
anything hardcoded in this script. See that file's own "notes" for how the
current 2026 profile was built and its caveats.

Output (JSON to stdout)
------------------------
{
  "match": "match1",
  "phases": {"auto_start":.., "auto_end":.., "teleop_start":..,
             "endgame_start":.., "match_end":..},
  "shift_changes": [.., .., .., ..],
  "confidence": {"back_half": "high"|"low", "front_half": "high"|"low"},
  "margins": {"back_half": .., "front_half": ..},
  "runner_up": {"back_half": {...}, "front_half": {...}},
  "candidates": {"<file>.wav": [{"t_sec":.., "score":..}, ...], ...},
  "aborted": bool
}

Usage
-----
  python pipeline/01_audio.py --video match1.mp4 --save --viz

Install: pip install numpy scipy matplotlib
Requires: ffmpeg on PATH
"""

import argparse, json, pathlib, shutil, subprocess, sys
from fractions import Fraction

import numpy as np
from scipy.io import wavfile
from scipy.signal import correlate, find_peaks, resample_poly
from scipy.fft import fft, ifft, next_fast_len

ROOT             = pathlib.Path(__file__).parent.parent
DATA_DIR         = ROOT / "data"
AUDIO_DIR        = DATA_DIR / "audio"
FIELD_AUDIO_DIR  = DATA_DIR / "field_audio"
CUE_PROFILE_DIR  = DATA_DIR / "cue_profiles"   # per-year profiles, see load_cue_profile()

SR = 22050
DEFAULT_YEAR = 2026

# Minimum separation between two candidate peaks of the SAME reference
# file's score curve, so one physical cue occurrence (which spans a few
# hundred ms and smears the correlation peak a bit) isn't picked twice as
# two different occurrences. Real repeats of the same file in this
# sequence (end.wav x2, shift_change.wav x4) are always tens of seconds
# apart at minimum, so this only needs to be bigger than one cue's own
# smear, not anywhere near the real inter-occurrence spacing.
MIN_PEAK_GAP_SEC = 2.0

# A chain's/pair's confidence is "high" only if its total score beats its
# runner-up (same slots, winning candidates excluded) by at least this
# fraction of the winner's own total. UNVALIDATED heuristic threshold --
# exists so a thin margin gets flagged for human review instead of quietly
# asserting a possibly-wrong answer, per explicit design requirement.
CONFIDENCE_MARGIN_FRAC = 0.15

ABORT_SCORE_THRESHOLD = 0.3   # see prior discussion; still unvalidated

# Peak bonus a perfectly-matched gap contributes, added on top of the two
# candidates' own matched-filter scores (which individually range roughly
# 0.0-0.5). Set high enough that gap-consistency -- not raw score -- is the
# dominant signal for these near-exact links, since raw score alone is what
# broke match7 (a wrong-but-louder shift_change peak) and match8 (a
# noise-floor resume.wav peak).
GAP_BONUS_MAX = 1.0


def gap_bonus(gap: float, mean: float, tol: float, max_bonus: float = GAP_BONUS_MAX) -> float:
    """Gaussian bonus peaking at `max_bonus` when gap==mean, falling off
    with distance in units of `tol`. Not a claim that real timing jitter is
    Gaussian -- just a smooth, single-peaked shape with the right qualitative
    behavior (near mean = confident match, far from mean = ~0 contribution)."""
    return max_bonus * float(np.exp(-0.5 * ((gap - mean) / tol) ** 2))


def gap_tolerance(stdev: float, floor: float = 0.3, k: float = 3.0) -> float:
    """k standard deviations, floored so a still-small profile sample
    doesn't produce an unrealistically brittle tolerance for an
    already-tight gap (e.g. teleop_start->shift1's stdev=0.022s at n=6
    alone would give an absurdly narrow window)."""
    return max(k * stdev, floor)


# ---------------------------------------------------------------------------
# Cue profile (data/cue_profiles/<year>.json)
# ---------------------------------------------------------------------------
#
# Sequence/timing is year-specific (cue identities/order, whether
# shift_change happens at all, and every gap's mean+stdev) -- see that
# file's own "notes" for how it was built and its known caveats (most
# importantly: auto_end->teleop_start is the one MANUAL transition and its
# mean/stdev must never be used as a tight prior; and the auto_start/
# auto_end-adjacent gaps carry extra measurement noise from those two
# clips' softer correlation peaks, not necessarily real timing variance).

def load_cue_profile(year: int) -> dict:
    path = CUE_PROFILE_DIR / f"{year}.json"
    if not path.exists():
        sys.exit(f"[error] no cue profile for year {year}: {path}\n"
                 f"  Build one from --discover output across several confirmed-{year} matches.")
    return json.loads(path.read_text())


def build_back_half(profile: dict) -> tuple[list[tuple[str, str]], dict[tuple[int, int], tuple[float, float]]]:
    """From profile['sequence'] (index 0=auto_start, 1=auto_end -- both
    front-half; index 2 onward=teleop_start..match_end -- back-half), build
    the back-half slot list (name, file) and its gap-prior dict, skipping
    any gap flagged "manual" (there should only ever be one: the entry
    immediately after auto_end, i.e. teleop_start's own incoming gap, which
    sits BEFORE back_seq[0] and is therefore not even a within-back-half
    transition -- the skip check is defensive, not load-bearing)."""
    back_seq = profile["sequence"][2:]
    slots = [(e["name"], e["file"]) for e in back_seq]
    priors = {}
    for i in range(1, len(back_seq)):
        g = back_seq[i]["gap_from_prev"]
        if g is None or g.get("manual"):
            continue
        priors[(i - 1, i)] = (g["mean"], gap_tolerance(g["stdev"]))
    return slots, priors


def auto_gap_prior(profile: dict) -> tuple[float, float]:
    g = profile["sequence"][1]["gap_from_prev"]   # auto_start -> auto_end
    return (g["mean"], gap_tolerance(g["stdev"]))


def auto_duration_range(profile: dict, margin: float = 3.0) -> tuple[float, float]:
    """Hard sanity gate for the front-half pair search -- generous min/max
    from the profile's observed auto_start->auto_end range, padded by
    `margin` seconds. Coarser than the Gaussian gap_bonus; exists so an
    absurd duration can't win purely by having two loud-but-wrong peaks
    (see docs note: this is what let match2's auto_start get stolen by an
    intro-CG artifact before this gate existed)."""
    g = profile["sequence"][1]["gap_from_prev"]
    return (max(0.0, g["min"] - margin), g["max"] + margin)


def auto_lookback(profile: dict, margin: float = 5.0) -> float:
    """Default search window before teleop_start for auto_start/auto_end:
    the profile's observed max auto_start->auto_end plus its observed max
    auto_end->teleop_start (the manual link -- use its max, not mean, since
    the window must not clip a legitimately-longer-than-average transition),
    plus a flat margin for slack."""
    auto_end_gap = profile["sequence"][1]["gap_from_prev"]
    teleop_gap = profile["sequence"][2]["gap_from_prev"]
    return auto_end_gap["max"] + teleop_gap["max"] + margin


# ---------------------------------------------------------------------------
# Audio loading
# ---------------------------------------------------------------------------

def check_ffmpeg():
    if shutil.which("ffmpeg") is None:
        sys.exit("[error] ffmpeg not found on PATH")


def extract_match_audio(video_path: pathlib.Path, no_cache: bool = False) -> pathlib.Path:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    out_path = AUDIO_DIR / f"{video_path.stem}.wav"
    if out_path.exists() and not no_cache:
        print(f"[audio] using cached {out_path}", file=sys.stderr)
        return out_path
    check_ffmpeg()
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
           "-i", str(video_path), "-ac", "1", "-ar", str(SR), "-vn", str(out_path)]
    print(f"[audio] extracting -> {out_path}", file=sys.stderr)
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        sys.exit(f"[error] ffmpeg failed: {result.stderr.decode()[:500]}")
    return out_path


def load_wav_mono(path: pathlib.Path, target_sr: int = SR) -> np.ndarray:
    sr, data = wavfile.read(path)
    if data.dtype.kind == "i":
        data = data.astype(np.float32) / np.iinfo(data.dtype).max
    elif data.dtype.kind == "u":
        data = (data.astype(np.float32) - 128) / 128
    else:
        data = data.astype(np.float32)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != target_sr:
        frac = Fraction(target_sr, sr).limit_denominator(1000)
        data = resample_poly(data, frac.numerator, frac.denominator).astype(np.float32)
    return data


# ---------------------------------------------------------------------------
# Matched filtering
# ---------------------------------------------------------------------------

def matched_filter_scores(match: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Energy-normalized matched filter -- bounded [-1, 1] cosine similarity
    between match[i:i+len(ref)] and ref at every alignment i. See module
    docstring: individually noisy on real broadcast audio, which is why
    this script never trusts a single score in isolation."""
    L = len(ref)
    if len(match) < L:
        return np.array([])
    raw = correlate(match, ref, mode="valid", method="fft")
    sq = match.astype(np.float64) ** 2
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    window_energy = csum[L:] - csum[:-L]
    window_rms = np.sqrt(np.maximum(window_energy, 1e-12))
    ref_norm = float(np.sqrt(np.sum(ref.astype(np.float64) ** 2))) + 1e-12
    return raw / (window_rms * ref_norm)


def matched_filter_scores_phat(match: np.ndarray, ref: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """GCC-PHAT (phase-transform generalized cross-correlation): whitens the
    cross-power spectrum by its own magnitude before inverse-transforming,
    so alignment is driven by phase (temporal) structure rather than which
    frequency bins happen to carry the most energy. Standard fix in
    acoustics for exactly what plain amplitude correlation struggles with
    here -- EQ, compression, reverb, and other broadcast-audio processing
    that reshapes a sound's spectral envelope without destroying its phase
    structure. A perfect noiseless match still peaks at ~1.0 here (same
    scale as matched_filter_scores' Cauchy-Schwarz bound), since a spectrum
    divided by its own magnitude everywhere is an all-phase, unit-magnitude
    signal whose inverse FFT is a unit-height delta at zero lag -- but
    unlike plain correlation, off-peak values aren't pulled up by loud-but-
    uncorrelated content, since PHAT discards magnitude entirely.

    Indexing (which output sample is lag 0) verified by hand against
    scipy.signal.correlate(match, ref, mode='valid', method='fft') on
    synthetic data before trusting this on real audio -- see dev notes.

    TRIED, REGRESSED -- do not use as the default (see --algo, still
    exposed as "phat" only so this negative result stays reproducible).
    Tested against the 6-match reliable set: match6's previously-clean
    back-half chain broke outright (wrong teleop_start, confidence dropped
    to low), front-half confidence dropped to low on all 6, and match1's
    auto_start regressed from correct (5.77s) to wrong (8.10s). Read: PHAT
    whitens EVERY frequency bin to equal magnitude, which is the right move
    for a broadband source signal (its classic use case is speech) but
    wrong here -- the field_audio cue spectrograms show energy concentrated
    in a harmonic comb (a handful of narrow bands), not spread broadband.
    Blanket-whitening gives the many bins that carry only crowd/commentary
    noise the same weight as the few bins that actually carry the cue,
    which hurts more than the EQ/reverb robustness helps. See
    matched_filter_scores_roth for a less aggressive middle ground tried
    next (down-weight only where the BROADCAST AUDIO is loud, not every bin
    indiscriminately).
    """
    L = len(ref)
    if len(match) < L:
        return np.array([])
    n_full = len(match) + L - 1
    n_fft = next_fast_len(n_full)
    X = fft(match, n_fft)
    Y = fft(ref, n_fft)
    cross = X * np.conj(Y)
    whitened = cross / (np.abs(cross) + eps)
    full = ifft(whitened).real
    return full[:len(match) - L + 1]


def matched_filter_scores_roth(match: np.ndarray, ref: np.ndarray, sr: int = SR,
                               smooth_hz: float = 50.0, eps_frac: float = 1e-6) -> np.ndarray:
    """ROTH-weighted generalized cross-correlation: down-weight the
    cross-power spectrum by 1/Gxx(f), where Gxx is the MATCH track's own
    (smoothed) power spectrum -- not the reference's, and not a blanket
    equal-weighting like PHAT. This suppresses frequency bands where the
    broadcast audio itself is naturally loud (crowd noise, commentary
    formants) while leaving bands where the background is already quiet --
    which is exactly where a real cue would stand out most -- close to
    their original amplitude-weighted contribution. Middle ground between
    matched_filter_scores (no frequency reweighting at all) and
    matched_filter_scores_phat (full magnitude whitening, which regressed --
    see that docstring for why a narrowband/comb-shaped cue signal doesn't
    tolerate PHAT's blanket approach).

    Gxx is a single periodogram of the WHOLE match track (reusing the FFT
    already computed for the cross-spectrum, so this is ~free), boxcar-
    smoothed across frequency (smooth_hz) to get a stable envelope rather
    than one noisy single-realization periodogram. Re-normalized by the
    same energy-normalization matched_filter_scores uses so the output
    lands on a comparable scale -- the DP/confidence-margin/abort-threshold
    machinery downstream was tuned against that scale and shouldn't need
    separate retuning per algorithm.
    """
    L = len(ref)
    if len(match) < L:
        return np.array([])
    n_full = len(match) + L - 1
    n_fft = next_fast_len(n_full)
    X = fft(match, n_fft)
    Y = fft(ref, n_fft)
    cross = X * np.conj(Y)

    Gxx = np.abs(X) ** 2
    bin_hz = sr / n_fft
    width = max(1, int(round(smooth_hz / bin_hz)))
    if width > 1:
        # Cumsum-based moving average -- O(n_fft) regardless of width.
        # np.convolve here would be O(n_fft * width); with n_fft in the
        # millions (a multi-minute track at 22050 Hz) and width itself in
        # the thousands (bin_hz is sub-0.01 Hz at this length), that's
        # ~10^10+ operations and hangs for minutes -- learned the hard way.
        # Edge-padded + cumsum'd; verified against a convolve('valid')
        # reference on padded input to floating-point precision.
        half = width // 2
        padded = np.pad(Gxx, (half, width - 1 - half), mode="edge")
        csum = np.concatenate(([0.0], np.cumsum(padded)))
        Gxx = (csum[width:] - csum[:-width]) / width
    eps = Gxx.mean() * eps_frac
    weighted = cross / (Gxx + eps)
    full = ifft(weighted).real
    raw = full[:len(match) - L + 1]

    # Gxx already accounts for overall background loudness (one global
    # estimate per frequency, not per-window), so what's left is a single
    # constant rescale -- NOT a per-lag local-energy division like plain
    # matched_filter_scores uses, which would reintroduce exactly the local-
    # loudness bias this weighting is meant to remove.
    ref_norm = float(np.sqrt(np.sum(ref.astype(np.float64) ** 2))) + 1e-12
    scale = float(np.sqrt(Gxx.mean())) * ref_norm + 1e-12
    return raw / scale


def get_all_candidates(scores: np.ndarray, sr: int,
                       min_gap_sec: float = MIN_PEAK_GAP_SEC) -> list[dict]:
    """Every local-maximum peak in `scores` at least min_gap_sec apart --
    no score/prominence cutoff. Deliberately unfiltered: a weak true cue
    (match7) must survive into this list for the chain search to have any
    chance of finding it."""
    if len(scores) == 0:
        return []
    min_gap_samples = max(1, int(min_gap_sec * sr))
    idx, _ = find_peaks(scores, distance=min_gap_samples)
    if len(idx) == 0:
        idx = np.array([int(np.argmax(scores))])
    return [{"t_sec": float(i / sr), "score": float(scores[i])} for i in sorted(idx)]


# ---------------------------------------------------------------------------
# Joint chain DP
# ---------------------------------------------------------------------------

def solve_chain(slot_lists: list[list[dict]],
                gap_priors: dict[tuple[int, int], tuple[float, float]] | None = None
                ) -> tuple[float, list[dict | None]]:
    """
    Forward DP: pick exactly one candidate per slot, times strictly
    increasing across slots (in the given order), maximizing summed score
    PLUS a gap-consistency bonus (see gap_bonus/build_back_half) for any
    transition (i-1, i) that has a measured prior -- this is what makes the
    chain trust "this gap matches the known-exact pattern" over "this one
    candidate happens to have the loudest own score", which raw-score
    maximization alone got wrong on real matches (see module docstring).
    O(n * K^2) where K = max candidates in any one slot -- trivially cheap
    at the scale here (tens to low hundreds of candidates per file).

    Returns (-inf, [None]*n) if any slot is empty or no valid increasing
    chain exists at all.
    """
    gap_priors = gap_priors or {}
    n = len(slot_lists)
    if n == 0 or any(len(s) == 0 for s in slot_lists):
        return float("-inf"), [None] * n

    dp = [[(c["score"], -1) for c in slot_lists[0]]]
    for i in range(1, n):
        prev_list, prev_dp = slot_lists[i - 1], dp[i - 1]
        prior = gap_priors.get((i - 1, i))
        cur = []
        for c in slot_lists[i]:
            best_score, best_prev = float("-inf"), -1
            for k, pc in enumerate(prev_list):
                if pc["t_sec"] < c["t_sec"] and prev_dp[k][0] > float("-inf"):
                    bonus = gap_bonus(c["t_sec"] - pc["t_sec"], *prior) if prior else 0.0
                    s = prev_dp[k][0] + c["score"] + bonus
                    if s > best_score:
                        best_score, best_prev = s, k
            cur.append((best_score, best_prev))
        dp.append(cur)

    last_scores = [s for s, _ in dp[-1]]
    if not last_scores or max(last_scores) == float("-inf"):
        return float("-inf"), [None] * n
    idx = int(np.argmax(last_scores))
    total = last_scores[idx]
    chain = [None] * n
    for i in range(n - 1, -1, -1):
        chain[i] = slot_lists[i][idx]
        idx = dp[i][idx][1]
    return total, chain


def chain_with_runner_up(slot_lists: list[list[dict]],
                         gap_priors: dict[tuple[int, int], tuple[float, float]] | None = None
                         ) -> dict:
    """Best chain + a runner-up found by re-solving with EVERY candidate the
    winner used removed from EVERY slot (not just its own slot) -- several
    slots here (the 4 shift_change slots) draw from the same underlying
    file's candidate list, so stripping only per-slot would let the
    runner-up reuse 3 of the winner's 4 shift picks and come back
    suspiciously close in score without being a genuinely different
    interpretation of the chain."""
    total, chain = solve_chain(slot_lists, gap_priors)
    if total == float("-inf"):
        return {"total": None, "chain": [None] * len(slot_lists),
                "runner_up_total": None, "confidence": "low", "margin": None}

    used_ids = {id(c) for c in chain if c is not None}
    stripped = [[c for c in slot if id(c) not in used_ids] for slot in slot_lists]
    runner_total, _ = solve_chain(stripped, gap_priors)

    if runner_total == float("-inf"):
        margin = 1.0   # no valid alternative at all -- maximally confident
    else:
        margin = (total - runner_total) / max(abs(total), 1e-9)
    confidence = "high" if margin >= CONFIDENCE_MARGIN_FRAC else "low"
    return {"total": total, "chain": chain, "runner_up_total": runner_total,
            "confidence": confidence, "margin": round(margin, 3)}


def best_pair_with_runner_up(start_c: list[dict], end_c: list[dict],
                             window_lo: float, window_hi: float,
                             duration_range: tuple[float, float],
                             gap_prior: tuple[float, float]) -> dict:
    """Same idea as chain_with_runner_up but for the 2-slot front half,
    restricted to candidates within [window_lo, window_hi). `duration_range`
    is a coarse hard sanity gate (see auto_duration_range()); `gap_prior` is
    the finer Gaussian bonus (see auto_gap_prior())."""
    starts = [c for c in start_c if window_lo <= c["t_sec"] < window_hi]
    ends   = [c for c in end_c   if window_lo <= c["t_sec"] < window_hi]

    def best(starts, ends):
        best_pair, best_total = None, float("-inf")
        lo, hi = duration_range
        for s in starts:
            for e in ends:
                dur = e["t_sec"] - s["t_sec"]
                if not (lo <= dur <= hi):
                    continue
                total = s["score"] + e["score"] + gap_bonus(dur, *gap_prior)
                if total > best_total:
                    best_total, best_pair = total, (s, e)
        return best_total, best_pair

    total, pair = best(starts, ends)
    if pair is None:
        return {"total": None, "pair": None, "runner_up_total": None,
                "confidence": "low", "margin": None,
                "window": [round(window_lo, 2), round(window_hi, 2)]}

    starts2 = [c for c in starts if c is not pair[0]]
    ends2   = [c for c in ends if c is not pair[1]]
    runner_total, _ = best(starts2, ends2)
    margin = 1.0 if runner_total == float("-inf") else (total - runner_total) / max(abs(total), 1e-9)
    confidence = "high" if margin >= CONFIDENCE_MARGIN_FRAC else "low"
    return {"total": total, "pair": pair, "runner_up_total": runner_total,
            "confidence": confidence, "margin": round(margin, 3),
            "window": [round(window_lo, 2), round(window_hi, 2)]}


# ---------------------------------------------------------------------------
# Anchor-and-localize assignment (alternative to the joint DP above)
# ---------------------------------------------------------------------------
#
# The DP scores the WHOLE chain additively, which lets a distant, unrelated,
# louder candidate outscore a correctly-positioned-but-weaker one -- this is
# what actually broke match7 (see conversation history / module docstring):
# the true shift1 (score 0.157, correctly ~9.9s after the true teleop_start)
# lost to a candidate 44s later (score 0.35) that fit ITS OWN neighbors well
# but wasn't really part of the true chain -- the DP had no way to make a
# 44s-away candidate ineligible, only less rewarded.
#
# This flips the strategy: take the single highest-confidence candidate
# across EVERY file (one global pool, not per-file top-K), assume it's
# real, and use the profile's gap means to PREDICT where every other slot
# should be. Search each prediction only within a narrow window in the
# already-computed candidate list -- a false candidate 44s from its
# predicted slot isn't competing on score anymore, it's just outside the
# window entirely. If the top anchor doesn't produce a complete chain, fall
# through to the next-best global candidate.
#
# Costs essentially nothing extra over the DP path: the expensive step
# (correlating each reference file across the whole track) already has to
# run once regardless of assignment strategy, to know what candidates exist
# anywhere. Everything below is filtering already-computed candidate lists.
# Also unifies front+back half into one pass over the profile's full
# sequence, instead of the DP path's special-cased front/back split.

# How many gap-tolerance-widths (combined in quadrature across every gap
# crossed) to search around a predicted slot time. Wider than the DP's soft
# Gaussian falloff since this is a hard cutoff -- missing the true
# candidate here means the slot goes unfound, so err generous.
ANCHOR_SEARCH_K = 4.0

# Tolerance floor used only when a prediction's path crosses the one manual
# gap (auto_end -> teleop_start). Wider than the ordinary 0.3s floor because
# that gap is known to vary sub-second to 5+ seconds across events -- a
# tight window here would systematically miss the true candidate on exactly
# the matches where this matters most.
MANUAL_GAP_TOL_FLOOR = 3.0

# How many local-background MAD-units a predicted window's peak must clear
# to count as "found" -- see local_presence(). UNVALIDATED starting point;
# expect to tune once run against the ground-truth matches.
LOCAL_Z_THRESHOLD = 4.0

# How far beyond a predicted search window to sample for the LOCAL
# background estimate used by local_presence(). Wide enough to get a stable
# median/MAD (needs >=100 samples' worth), narrow enough to still reflect
# "typical background right around here" rather than the whole match.
LOCAL_BACKGROUND_MARGIN_SEC = 15.0

# How many z-units a sample loses per (distance-from-predicted-center /
# base_tol)^2. The search window itself is deliberately wider than the raw
# gap tolerance (ANCHOR_SEARCH_K) so an imprecisely-localized real cue isn't
# clipped out -- but without this penalty, "significant anywhere in that
# wide window" is too permissive: on match7 it picked up an unrelated peak
# 4s after auto_start as "auto_end" instead of the (weaker, but correctly
# ~21s later) real one. At exactly 1 base_tol away a sample needs
# PRESENCE_DISTANCE_PENALTY extra z-units of raw significance just to break
# even with a sample sitting right at the predicted center.
PRESENCE_DISTANCE_PENALTY = 3.0


def local_presence(scores: np.ndarray, sr: int, predicted_t: float, half_width: float,
                   center_tol: float, background_margin: float = LOCAL_BACKGROUND_MARGIN_SEC,
                   z_threshold: float = LOCAL_Z_THRESHOLD) -> dict | None:
    """
    Statistical presence test within a narrow predicted window: is there a
    sample that's BOTH a significant outlier against the LOCAL background
    (median + MAD of the surrounding margin region, excluding the window
    itself) AND reasonably close to the predicted center -- not just "the
    highest value inside the window", which is still "found" even when
    that's an unrelated peak near the window's edge (see
    PRESENCE_DISTANCE_PENALTY docstring for why the plain window-max
    version was too permissive).

    Compares against a LOCAL background (not the whole track's noise floor)
    because correlation noise level genuinely varies over a multi-minute
    match -- crowd-noise stretches vs. quiet ones -- so a single global
    threshold would be too strict in quiet sections and too loose in loud
    ones. MAD (median absolute deviation, scaled by 1.4826 to be a
    consistent std estimator for roughly-normal data) is used instead of
    plain std so a stray strong peak inside the background region itself
    doesn't inflate the estimate and mask a real detection.

    `center_tol` is the pre-widening base tolerance from predict_slot_time
    (i.e. half_width / ANCHOR_SEARCH_K) -- the "how precise do we actually
    expect this gap to be" scale, used only for the distance penalty, not
    for the window bounds themselves.

    Returns None ("not found at all", not just "found weakly") if nothing
    in the window clears z_threshold after the distance penalty.
    """
    n = len(scores)
    lo_idx = max(0, int((predicted_t - half_width) * sr))
    hi_idx = min(n, int((predicted_t + half_width) * sr))
    if hi_idx <= lo_idx:
        return None
    window = scores[lo_idx:hi_idx]
    if not np.any(np.isfinite(window)):
        return None

    bg_lo = max(0, int((predicted_t - half_width - background_margin) * sr))
    bg_hi = min(n, int((predicted_t + half_width + background_margin) * sr))
    background = np.concatenate([scores[bg_lo:lo_idx], scores[hi_idx:bg_hi]])
    background = background[np.isfinite(background)]
    if len(background) < 100:
        return None

    bg_median = float(np.median(background))
    bg_mad = float(np.median(np.abs(background - bg_median))) * 1.4826 + 1e-9

    z_window = np.where(np.isfinite(window), (window - bg_median) / bg_mad, -np.inf)
    center_idx = (predicted_t - lo_idx / sr) * sr
    dist_sec = np.abs(np.arange(len(window)) - center_idx) / sr
    ct = max(center_tol, 1e-6)
    penalty = PRESENCE_DISTANCE_PENALTY * (dist_sec / ct) ** 2
    combined = z_window - penalty

    peak_offset = int(np.argmax(combined))
    peak_z = z_window[peak_offset]
    if not np.isfinite(peak_z) or peak_z < z_threshold:
        return None
    peak_score = float(window[peak_offset])
    return {"t_sec": (lo_idx + peak_offset) / sr, "score": peak_score, "z": round(float(peak_z), 2)}


def mask_scores_near(scores: np.ndarray, sr: int, t_sec: float,
                     radius: float = MIN_PEAK_GAP_SEC) -> np.ndarray:
    """Copy of `scores` with a small region around t_sec set to -inf, so a
    runner-up search (see anchor_with_runner_up) can't rediscover the exact
    same peak local_presence already used."""
    masked = scores.copy()
    lo = max(0, int((t_sec - radius) * sr))
    hi = min(len(scores), int((t_sec + radius) * sr))
    masked[lo:hi] = -np.inf
    return masked


def build_candidate_pool(candidates_by_file: dict[str, list[dict]]) -> list[dict]:
    """Flatten every file's candidates into one list, each tagged with its
    source file, sorted by score descending -- the highest-confidence
    detection across the WHOLE match, regardless of which cue it is."""
    pool = [{**c, "file": fname} for fname, cs in candidates_by_file.items() for c in cs]
    pool.sort(key=lambda c: -c["score"])
    return pool


def predict_slot_time(sequence: list[dict], anchor_idx: int, anchor_t: float,
                      target_idx: int, search_k: float = ANCHOR_SEARCH_K
                      ) -> tuple[float, float, float]:
    """Predicted absolute time for `target_idx`, propagated from
    `anchor_idx` at `anchor_t` by walking the profile's gap means between
    them (forward or backward). Returns (predicted_time, search_half_width,
    base_tol): base_tol is each crossed gap's tolerance combined in
    quadrature at its own scale (used by local_presence to penalize
    distance from the predicted center); search_half_width = search_k *
    base_tol is how far out the search window itself extends (wider, so a
    real-but-imprecisely-localized cue isn't clipped out of consideration
    entirely). Uses the wider manual-gap floor if that link is crossed."""
    if target_idx == anchor_idx:
        return anchor_t, 0.0, 0.0
    lo, hi = (anchor_idx, target_idx) if target_idx > anchor_idx else (target_idx, anchor_idx)
    offset, var = 0.0, 0.0
    for k in range(lo + 1, hi + 1):
        g = sequence[k]["gap_from_prev"]
        floor = MANUAL_GAP_TOL_FLOOR if g.get("manual") else 0.3
        tol = gap_tolerance(g["stdev"], floor=floor)
        offset += g["mean"]
        var += tol ** 2
    base_tol = var ** 0.5
    half_width = search_k * base_tol
    predicted = anchor_t + offset if target_idx > anchor_idx else anchor_t - offset
    return predicted, half_width, base_tol


def evaluate_anchor(sequence: list[dict], scores_by_file: dict[str, np.ndarray],
                    anchor_idx: int, anchor_c: dict, sr: int = SR,
                    z_threshold: float = LOCAL_Z_THRESHOLD) -> dict:
    """Assume `anchor_c` is slot `anchor_idx`; predict + run a LOCAL
    presence test (local_presence, not "highest score in the window") for
    every other slot. Returns the resulting chain, total score, and count
    of slots found -- a chain missing slots is still returned, since the
    caller ranks hypotheses on (found, score) together, not either alone."""
    n = len(sequence)
    chain = [None] * n
    chain[anchor_idx] = anchor_c
    for j in range(n):
        if j == anchor_idx:
            continue
        fname = sequence[j]["file"]
        scores = scores_by_file.get(fname)
        if scores is None:
            continue
        predicted_t, half_width, base_tol = predict_slot_time(sequence, anchor_idx, anchor_c["t_sec"], j)
        hit = local_presence(scores, sr, predicted_t, half_width, base_tol, z_threshold=z_threshold)
        if hit is not None:
            chain[j] = hit

    # Each slot above was found independently against its OWN prediction --
    # nothing yet guarantees the results are mutually consistent as a
    # whole. A wrong anchor hypothesis (e.g. off-by-one on which
    # shift_change occurrence it actually is) can still pull in OTHER real
    # cues near each of its own (systematically shifted) predictions,
    # producing a chain that looks complete/well-scored per-slot but isn't
    # actually in sequence order -- caught this happening on match7 before
    # this check existed (a resulting teleop_start that landed AFTER its
    # own auto_end). Enforce strict chronological order across the whole
    # chain by dropping any slot that doesn't advance past the last kept
    # one; the DP got this for free from its ordering constraint, this is
    # the equivalent guardrail here.
    last_t = float("-inf")
    for j in range(n):
        c = chain[j]
        if c is None:
            continue
        if c["t_sec"] <= last_t:
            chain[j] = None
            continue
        last_t = c["t_sec"]

    total_score = sum(c["score"] for c in chain if c is not None)
    found = sum(1 for c in chain if c is not None)
    return {"chain": chain, "total_score": total_score, "found": found}


def anchor_search(sequence: list[dict], candidates_by_file: dict[str, list[dict]],
                  scores_by_file: dict[str, np.ndarray], max_anchors: int = 20,
                  sr: int = SR, z_threshold: float = LOCAL_Z_THRESHOLD) -> dict:
    """Try candidates from the global pool (candidates_by_file, the
    already-extracted whole-track peaks) in descending score order as the
    anchor -- this step is deliberately still a global search, not local,
    since we have no prior on where the FIRST slot should be. For each
    anchor, try every slot it could plausibly be (its file may be used by
    more than one slot -- shift_change.wav x4, end.wav x2), evaluating each
    via evaluate_anchor's local presence test against scores_by_file (the
    raw score curves), and keep the best (found, score) hypothesis seen.
    Stops early once a fully complete chain is reached; otherwise tries up
    to `max_anchors` candidates and returns whichever attempt found the
    most slots (score as tiebreak)."""
    pool = build_candidate_pool(candidates_by_file)
    n = len(sequence)
    best = None
    for anchor_c in pool[:max_anchors]:
        slot_ids = [i for i, e in enumerate(sequence) if e["file"] == anchor_c["file"]]
        for idx in slot_ids:
            result = evaluate_anchor(sequence, scores_by_file, idx, anchor_c, sr, z_threshold)
            if best is None or (result["found"], result["total_score"]) > (best["found"], best["total_score"]):
                best = result
        if best and best["found"] == n:
            break
    if best is None:
        return {"chain": [None] * n, "total_score": None, "found": 0}
    return best


def anchor_with_runner_up(sequence: list[dict], candidates_by_file: dict[str, list[dict]],
                          scores_by_file: dict[str, np.ndarray], max_anchors: int = 20,
                          sr: int = SR, z_threshold: float = LOCAL_Z_THRESHOLD) -> dict:
    """Same runner-up-margin idea as chain_with_runner_up: re-run with every
    timestamp the winner used masked out of both the candidate pool (so a
    different anchor gets picked) and the raw score curves (so
    local_presence can't just rediscover the same peak), so the runner-up
    is a genuinely different hypothesis, not the same chain with one slot
    swapped."""
    best = anchor_search(sequence, candidates_by_file, scores_by_file, max_anchors, sr, z_threshold)
    n = len(sequence)
    if best["found"] == 0:
        return {**best, "runner_up_total": None, "confidence": "low", "margin": None}

    used = [(sequence[j]["file"], c["t_sec"]) for j, c in enumerate(best["chain"]) if c is not None]
    stripped_candidates = {
        fname: [c for c in cs if not any(f == fname and abs(c["t_sec"] - t) < 1e-6 for f, t in used)]
        for fname, cs in candidates_by_file.items()
    }
    stripped_scores = {fname: arr.copy() for fname, arr in scores_by_file.items()}
    for fname, t in used:
        if fname in stripped_scores:
            stripped_scores[fname] = mask_scores_near(stripped_scores[fname], sr, t)
    runner = anchor_search(sequence, stripped_candidates, stripped_scores, max_anchors, sr, z_threshold)

    total = best["total_score"]
    runner_total = runner["total_score"] if runner["found"] > 0 else None
    margin = 1.0 if runner_total is None else (total - runner_total) / max(abs(total), 1e-9)
    complete = best["found"] == n
    confidence = "high" if (complete and margin >= CONFIDENCE_MARGIN_FRAC) else "low"
    return {**best, "runner_up_total": runner_total, "confidence": confidence, "margin": round(margin, 3)}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, metavar="PATH")
    ap.add_argument("--year", type=int, default=DEFAULT_YEAR,
                    help=f"cue profile to use, data/cue_profiles/<year>.json (default: {DEFAULT_YEAR})")
    ap.add_argument("--algo", choices=["ncc", "phat", "roth"], default="ncc",
                    help="ncc = energy-normalized time-domain matched filter (default, "
                         "what the current cue_profiles were built from); "
                         "phat = GCC-PHAT phase-only correlation (tried, regressed -- see "
                         "matched_filter_scores_phat docstring); "
                         "roth = ROTH-weighted GCC, down-weights only where the broadcast "
                         "audio itself is loud (experimental, see matched_filter_scores_roth)")
    ap.add_argument("--assign", choices=["dp", "anchor"], default="dp",
                    help="dp = joint DP over the back half + windowed front-half pair search "
                         "(default); anchor = global anchor-and-localize over the full "
                         "sequence in one pass, with a local statistical presence test per "
                         "slot instead of picking whichever peak scores highest in a window "
                         "(experimental, see anchor_search/local_presence)")
    ap.add_argument("--z-threshold", type=float, default=LOCAL_Z_THRESHOLD,
                    help=f"--assign anchor only: local-background MAD-units a predicted "
                         f"window's peak must clear to count as found (default: {LOCAL_Z_THRESHOLD})")
    ap.add_argument("--min-gap", type=float, default=MIN_PEAK_GAP_SEC)
    ap.add_argument("--auto-lookback", type=float, default=None,
                    help="seconds before teleop_start to search for auto_start/auto_end "
                         "(default: derived from the year profile, see auto_lookback())")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--save", action="store_true", help="write data/<match>_phases.json")
    ap.add_argument("--viz", action="store_true")
    args = ap.parse_args()

    video_path = pathlib.Path(args.video)
    if not video_path.exists():
        sys.exit(f"[error] video not found: {video_path}")
    match_name = video_path.stem

    if not FIELD_AUDIO_DIR.exists():
        sys.exit(f"[error] {FIELD_AUDIO_DIR} not found")

    profile = load_cue_profile(args.year)
    back_half_slots, gap_priors_back = build_back_half(profile)
    front_gap_prior = auto_gap_prior(profile)
    front_duration_range = auto_duration_range(profile)
    lookback = args.auto_lookback if args.auto_lookback is not None else auto_lookback(profile)
    abort_file = profile.get("abort_file", "abort.wav")
    print(f"[profile] year={profile['year']} (n={profile['built_from']['sample_size']}) "
          f"lookback={lookback:.1f}s", file=sys.stderr)

    wav_path = extract_match_audio(video_path, no_cache=args.no_cache)
    match_audio = load_wav_mono(wav_path)
    print(f"[audio] match track: {len(match_audio) / SR:.1f}s @ {SR}Hz", file=sys.stderr)

    score_fn = {"ncc": matched_filter_scores,
               "phat": matched_filter_scores_phat,
               "roth": matched_filter_scores_roth}[args.algo]

    needed_files = {f for _, f in back_half_slots} | {"start.wav", abort_file}
    candidates: dict[str, list[dict]] = {}
    scores_by_file: dict[str, np.ndarray] = {}
    for fname in sorted(needed_files):
        p = FIELD_AUDIO_DIR / fname
        if not p.exists():
            print(f"[warn] missing reference clip: {p}", file=sys.stderr)
            continue
        ref = load_wav_mono(p)
        scores = score_fn(match_audio, ref)
        scores_by_file[fname] = scores
        candidates[fname] = get_all_candidates(scores, SR, args.min_gap)
        if fname != abort_file:
            print(f"[match] {fname}: {len(candidates[fname])} candidate(s)", file=sys.stderr)

    aborted, abort_score = False, None
    if abort_file in candidates and candidates[abort_file]:
        best_abort = max(candidates[abort_file], key=lambda c: c["score"])
        abort_score = best_abort["score"]
        aborted = abort_score >= ABORT_SCORE_THRESHOLD
        print(f"[abort] best score={abort_score:.3f}  aborted={aborted}", file=sys.stderr)

    phases, shift_changes = {}, []

    if args.assign == "anchor":
        result = anchor_with_runner_up(profile["sequence"], candidates, scores_by_file,
                                       sr=SR, z_threshold=args.z_threshold)
        n_slots = len(profile["sequence"])
        print(f"[anchor] confidence={result['confidence']} margin={result['margin']} "
              f"found={result['found']}/{n_slots} total={result['total_score']}", file=sys.stderr)
        for e, c in zip(profile["sequence"], result["chain"]):
            if c is None:
                continue
            if e["name"] == "shift_change":
                shift_changes.append(c["t_sec"])
            else:
                phases[e["name"]] = c["t_sec"]
        overall_confidence = result["confidence"]
        detail = {
            "confidence": {"overall": overall_confidence, "anchor": result["confidence"]},
            "margins": {"anchor": result["margin"]},
            "runner_up": {"anchor_total": result["runner_up_total"]},
            "found": f"{result['found']}/{n_slots}",
        }
    else:
        # --- back half: joint DP ---
        back_slot_lists = [candidates.get(fname, []) for _, fname in back_half_slots]
        back = chain_with_runner_up(back_slot_lists, gap_priors_back)
        print(f"[back-half] confidence={back['confidence']} margin={back['margin']} "
              f"total={back['total']}", file=sys.stderr)

        if back["chain"] and all(c is not None for c in back["chain"]):
            for (slot_name, _), c in zip(back_half_slots, back["chain"]):
                if slot_name == "shift_change":
                    shift_changes.append(c["t_sec"])
                else:
                    phases[slot_name] = c["t_sec"]

        # --- front half: windowed pair search before teleop_start ---
        front = {"confidence": "low", "margin": None, "pair": None}
        if "teleop_start" in phases:
            window_hi = phases["teleop_start"]
            window_lo = max(0.0, window_hi - lookback)
            front = best_pair_with_runner_up(candidates.get("start.wav", []),
                                             candidates.get("end.wav", []),
                                             window_lo, window_hi,
                                             front_duration_range, front_gap_prior)
            print(f"[front-half] confidence={front['confidence']} margin={front['margin']} "
                  f"window={front.get('window')}", file=sys.stderr)
            if front["pair"]:
                phases["auto_start"] = front["pair"][0]["t_sec"]
                phases["auto_end"] = front["pair"][1]["t_sec"]
        else:
            print("[front-half] skipped -- no teleop_start from back half", file=sys.stderr)

        # Overall is high only if BOTH stages are -- a locally-confident
        # front half built on a low-confidence back-half anchor (match8:
        # back-half margin 0.124 "low", but front-half still reported
        # "high" against that shaky teleop_start) is not actually
        # trustworthy, even though its own margin looks fine in isolation.
        overall_confidence = "high" if back["confidence"] == "high" and front["confidence"] == "high" else "low"
        detail = {
            "confidence": {"overall": overall_confidence,
                           "back_half": back["confidence"], "front_half": front["confidence"]},
            "margins": {"back_half": back["margin"], "front_half": front["margin"]},
            "runner_up": {"back_half_total": back["runner_up_total"],
                          "front_half_total": front.get("runner_up_total")},
        }

    print(f"[phases] {phases}", file=sys.stderr)
    print(f"[shift_changes] {shift_changes}", file=sys.stderr)

    output = {
        "match": match_name,
        "assign_mode": args.assign,
        "phases": {k: round(v, 3) for k, v in phases.items()},
        "shift_changes": [round(v, 3) for v in shift_changes],
        **detail,
        "aborted": aborted,
        "abort_score": round(abort_score, 4) if abort_score is not None else None,
        "candidates": {fname: [{"t_sec": round(c["t_sec"], 3), "score": round(c["score"], 4)}
                               for c in cs] for fname, cs in candidates.items()},
    }

    if args.save:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        out_path = DATA_DIR / f"{match_name}_phases.json"
        out_path.write_text(json.dumps(output, indent=2))
        print(f"[save] -> {out_path}", file=sys.stderr)

    if args.viz:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        files = sorted(needed_files)
        fig, axes = plt.subplots(len(files), 1, figsize=(14, 2.0 * len(files)), sharex=True)
        if len(files) == 1:
            axes = [axes]
        chosen = set(phases.values()) | set(shift_changes)
        for ax, fname in zip(axes, files):
            for c in candidates.get(fname, []):
                is_chosen = any(abs(c["t_sec"] - t) < 1e-6 for t in chosen)
                ax.axvline(c["t_sec"], color="green" if is_chosen else "orange",
                           alpha=0.9 if is_chosen else 0.35, linewidth=2 if is_chosen else 1)
                ax.plot(c["t_sec"], c["score"], "k.", markersize=3)
            ax.set_ylabel(fname, fontsize=8)
        axes[-1].set_xlabel("time (s)")
        fig.suptitle(match_name)
        fig.tight_layout()
        viz_path = AUDIO_DIR / f"{match_name}_cues.png"
        fig.savefig(viz_path, dpi=110)
        plt.close(fig)
        print(f"[viz] saved -> {viz_path}", file=sys.stderr)

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# Docs note: cue order + design history
# ---------------------------------------------------------------------------
# Sequence (start -> end -> resume -> shift_change x4 -> warning -> end)
# confirmed against a 2026 reference table (event names: MATCH start / AUTO
# ends / TELEOP & TRANSITION begins / ALLIANCE SHIFT starts x4 / END GAME
# begins / MATCH end / MATCH stopped) -- FIRST's public-facing themed cue
# names ("Cavalry Charge", "3 Bells", "POWER UP - Linear Popping", "Steam
# Whistle") differ from field_audio/*.wav's generic internal filenames but
# name the same cues in the same order.
#
# Ground-truth auto_start spot-checks (match1=5s, match2=6s, match4=5s,
# match6=6s, match7=17s "really faint", match8=no real cue/video cut before
# it) drove the two-stage design above: a plain top-1-score pick got 3/6
# right and failed on match2 (spurious early peak narrowly outscored the
# real cue -- fixed by cross-checking against end.wav/resume.wav, which
# only line up near the real 5.97s occurrence) and match7 (real cue simply
# wasn't in a top-8 list at all -- fixed by keeping every peak and letting
# the strong back-half chain narrow where to look for it).
