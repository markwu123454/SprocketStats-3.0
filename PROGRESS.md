# Progress & Working Notes

Companion to `README.md`. The README is the durable design doc and deliberately
carries no status. **This file is the opposite**: current state, what was
decided and why, what broke, and what's next. Expect it to go stale — that's
fine, it's a log, not a spec.

Last substantive update: 2026-08-16

---

## 1. Where things stand

### Data

| | Project | Pool | Labeled | Positive | Negative | Manifest |
|---|---|---|---|---|---|---|
| Round 1 | 260156 | 112,873 frames | 253 | 221 | 32 (13%) | `manifest.jsonl` |
| Round 2 | 279511 | 3,871 frames | 614 | 164 | 450 (73%) | `manifest_279511.jsonl` |

**Round 1 pool** — ~204 frames per match across the full video file, so it
includes non-gameplay footage. 201 distinct matches in the labeled subset.
Seasons: 2022×67, 2023×33, 2024×42, 2025×44, 2026×67.

**Round 2 pool** — 7 random frames from each of the 553 matches that have video,
downsampled from round 1's pool. Point classes so far: blue 584, red 568,
climbing 143, unknown 12.

**Underlying sample** (`better_sampling/sampling.py`) — stratified by
(year × week), cluster-sample 3 events per stratum, SRS 5 matches per event.
605 matches, 553 with video, 121 distinct events, 2022–2026. This is a proper
probability sample and is worth protecting; see §4 on uncertainty selection.

### Results

Two-channel vs merged, trained on round 1's 253 frames, 60 epochs, mean of the
last 7 epochs (not best-epoch — see §4):

| | Precision | Recall | F1 |
|---|---|---|---|
| 2-channel (class-agnostic eval) | 0.785 | 0.830 | 0.806 |
| merged (1 channel) | 0.806 | 0.844 | 0.824 |

**Verdict: inconclusive.** The 1.8-point gap is smaller than the within-run
epoch-to-epoch swing (~6 points) and roughly half the standard error implied by
a ~38-frame val set (~2.6 points on recall). Also confounded: halving the output
channels concentrates supervision, which helps on a tiny dataset for reasons
unrelated to the architectural argument.

**These numbers are retired.** The val set has changed, so anything measured
from here is not comparable to them.

---

## 2. Decisions and rationale

### D1 — Two models, two jobs: the box anchors, the keypoint locates

The keypoint sits at bumper level, so it dies whenever the robot's lower body is
occluded. A box covers the whole robot and survives on the upper half, and boxes
chain across frames far more reliably. So:

- A track is a chain of boxes; the box owns identity and continuity.
- A keypoint inside a box supplies that frame's field coordinate.
- No keypoint → position predicted from track history at lowered confidence,
  rather than the track breaking.

### D2 — Position must come from a ground-plane point

A homography is only valid for z=0 points. A bounding box spans many heights, so
projecting it smears the robot along the viewing direction by roughly
`h / tan(elevation)` — about 1.7m for a 1m robot at 30°. Bottom-edge is
*approximately* z=0 but is biased toward the camera and fails **silently and
without bound** under occlusion.

`homography/03_solve_pose.py` gives full pose (K, rvec, tvec), not just a
homography, so any pixel can be back-projected and intersected with the plane
`z = h` for whatever height that feature sits at. The homography is just h=0.

Degradation ladder, best to worst:

1. Bumper quad visible → fit known rigid rectangle. Best accuracy, gives yaw.
2. Ground keypoint visible → exact, h=0.
3. Only the top visible → top-center point + per-robot height (constant within a
   match, calibrated from frames where both ends are visible).
4. Nothing → predict from track, flag low confidence.

Currently only rung 2 is implemented.

### D3 — Labeling rules and why

**Center off-frame → don't label at all.** The previous rule clamped to the
nearest edge. Dropped because a global heatmap physically cannot represent an
off-image point (so clamping is the format forcing a lie into ground truth), the
clamped points teach a border bias, and "a little off" vs "very off" is an
annotator judgment that won't be applied consistently across 3,871 frames.
Rule is now about the *center*, not the robot: center inside → label normally
even if the robot is cut off; center outside → skip.

**Off-ground robots → `Climbing robot center`, dot on the robot.** Not on the
carpet: a plumb-line estimate for a hanging robot is the noisiest label in the
dataset, and it re-derives a coordinate you already have from before the climb
(a climbed robot is static). Dot on the robot is a zero-estimation click.

Criterion is **physical, not visual** — hanging from / supported by a climbing
structure, versus resting on the carpet or something it drove onto. A visual
criterion ("the ground point looks far from the robot") was rejected because
pixel displacement depends on camera elevation rather than robot height, so the
same physical situation classifies differently across the three embedded
broadcast views; because judging it requires first estimating the point you were
trying to avoid estimating; and because it is not recoverable — with camera pose
you can derive visual displacement from the physical fact, never the reverse.

**Alliance unreadable → `Unknown robot center`.** Position is good, only colour
is missing. Gives a robot with occluded bumpers somewhere to go instead of
forcing a guess or a skip.

**Genuinely indistinguishable → don't label.** For a robot with a pixel of
mechanism showing, an unlabeled negative is *correct*: the model can't learn it
either. This only becomes harmful for hard-but-learnable instances.

### D4 — Merged-alliance training mode

Detection ("is there a robot") and alliance classification ("what colour are the
bumpers") are separable, and the second is unanswerable from pixels when the
bumpers are occluded. Splitting the output by alliance forces the detector to
solve both at once.

Kept and defaulted-to on **design** grounds even though the metric is
inconclusive: one detection channel plus alliance resolved downstream handles
occluded-bumper robots, gives soft colour scores instead of a hard commitment,
and lets the 3-red/3-blue balanced assignment over tracks do the colour work
where it is far more reliable. Detection-at-parity plus better colour handling
is a win at Δ=0.

**Scope note:** that 3/3 constraint is **per view**, not per frame — see §3.

### D5 — Class routing (`model.py::_channel_for`)

| class | 2-channel | merged | why |
|---|---|---|---|
| blue / red | alliance channel | 0 | normal position label |
| unknown | dropped | 0 | position is good, colour isn't |
| climbing | dropped | dropped | dot is on the robot, not the carpet |

Everything stays in the manifest; the filtering happens at target-build time.
That's what keeps the labeling decisions reversible.

### D6 — Round 1 and round 2 are not mergeable

Not a sparsity difference, a **contradiction**. Under round 1's policy a hanging
robot got a blue/red dot on the carpet; under round 2's it gets a climbing label
and is dropped from targets. Same pixels, opposite supervision, 143 climbing
points. Round 1 is superseded, not merely older. `--manifest` / `--val-from`
exist for when two rounds *are* compatible.

### D7 — Prediction score means labeling priority, not confidence

Label Studio's confidence-ascending order is a work queue, so the score has to
rank by *how much a human is needed*. Returning 0.0 for an empty prediction
conflated "I confidently see nothing" with "I am totally unsure", which
front-loaded the queue with CGI intros, crowd shots and scoreboard graphics —
the direct cause of round 2's 73% negative rate.

Now: `min(peak scores)` if anything was detected, else `1 - max_prob` over the
pre-threshold heatmap. A blank graphic scores ~0.99 and sinks; a gameplay frame
that nearly fired sits ~0.7 and stays visible.

---

## 3. Bugs found

Fixed:

- `CLS_TO_CH[p["cls"]]` was a bare dict index over `{blue, red}` — the first
  batch containing an `unknown` or `climbing` point would have raised
  `KeyError`. Training would have died on the first run after pulling round 2.
- `LABEL_TO_CLS` didn't map the two new labels, so every unknown/climbing
  annotation would have been silently discarded at pull time.
- `03_predict.py` scored empty predictions 0.0 → see D7.
- `03_predict.py` resolved `paths.checkpoints` against the caller's cwd.
- `03_predict.py` had no guard against a `--merge-alliances` checkpoint, which
  would have pre-labeled every robot **blue** (channel 0 → `label_blue`).
- `01_pull.py` wrote a fixed manifest filename, so pulling a second project
  would have overwritten the first project's manifest. Added `--out`.
- Label config had `hotkey="r"` on both Red and Unknown.

Open:

- **`Unknown` and `Climbing` share `background="#FFFF00"`** — visually identical
  in the LS UI, so they can't be told apart when reviewing a labeled frame.
- **`heatmap_loss` has no ignore mask.** Every dropped or unlabeled point
  becomes a hard negative at weight 1.0. Right now that means the model is
  trained to actively suppress climbing robots. Acceptable for the moment
  (the box model carries existence), but it's the reason the climbing labels
  exist and they do nothing until this lands.
- **Stale docs**: `02_train.py`'s docstring and the README both claim validation
  holds out an entire season via `train.val_season`. The code calls
  `match_split(val_frac=...)` and there is no `val_season` key.

---

## 4. Measurement problems

These have blocked every comparison so far and matter more than any model change.

- **Val set too small.** ~169 scorable GT points → SE on recall ≈ 2.7 points.
  The merged-vs-split question cannot be answered at this size.
- **Best-epoch F1 is a biased statistic.** It's a max over ~60 noisy draws, and
  the bias grows with variance, so the noisier run gets flattered. Compare mean
  of the last N epochs, or an EMA. Run 3 seeds and report mean ± std.
- **Aggregate F1 can't see the hypothesis.** Merging channels was meant to help
  occluded robots. If ~15% of instances are occlusion cases and merging fixes a
  fifth of them, that's 0.45 points in aggregate — invisible against the noise.
  Needs recall **stratified by occlusion**. Cheap proxy with no new labels:
  bucket GT points by distance to the nearest other GT point in the frame.
- **Match-level split still leaks venue.** Matches from the same event share
  lighting, camera placement and graphics. With 121 events, event-level holdout
  is affordable. Better still, report a ladder — match (optimistic), event
  (realistic), season (the actual 2027 deployment question).
- **Round 2's val is 71% empty frames.** Read **recall** (computed only over GT
  points, so unbiased by the negative flood) and precision separately. Do not
  compare its F1 to round 1's.
- **Val must stay a random sample.** Round 2 got biased through *sort order*
  rather than deliberate selection. Any uncertainty-driven selection belongs in
  a round-3 top-up layered on top of a permanently random val set.

---

## 5. Other findings worth keeping

- **117 of 253 round-1 frames have more than 6 points** (up to 18). That's the
  split-screen: annotators label the same physical robot once per embedded view.
  So the "exactly six robots, none of them leave" constraint used for tracklet
  stitching, and the 3-red/3-blue colour assignment, are both **per-view**
  constraints. `mtmct` has to split views before applying either.
- **Broadcasts embed 2–3 camera feeds per frame** (`homography/00_split_views.py`
  recovers them via per-pixel temporal range). Program A therefore gets
  multi-view coverage for free — the thing that was supposed to be Program B's
  structural advantage.
- **The main camera doesn't move during the match** in recent seasons, so a
  single aggregated static pose per view per match is valid, and averaging tag
  centroids across frames is what makes 15–50px tags usable at all.
- **Pre-labeling anchors annotators.** Humans nudge a misplaced dot readily but
  under-notice an *absent* one — so pre-labels tend to preserve exactly the
  false negatives (occluded robots) you're trying to fix. Mitigation: instruct
  annotators to **count robots first**, then adjust positions. Worth auditing
  ~50 frames labeled from scratch against the same frames labeled from
  pre-labels.
- **Amodal label noise is unmeasured.** "Where the drivebase would be, as if
  fully visible" is a judgment call, and the rule forbidding use of other frames
  (correct for training) means the val metric measures agreement-with-a-guess.
  Two annotators on the same few hundred frames, stratified by occlusion, would
  give the ceiling. A small temporally-informed gold set would separate model
  error from label noise.
- **Labeling cost**: ~30–40 hours of human time for 3,871 frames at ~30s each.
  That's why schema decisions were front-loaded.

---

## 6. Next actions

Immediate:

1. Train on round 2 only, both modes:
   `python 02_train.py --manifest manifest_279511.jsonl --epochs 60`
   `python 02_train.py --manifest manifest_279511.jsonl --merge-alliances --epochs 60`
   Expect precision up, recall flat or down — 137 positive training frames vs
   round 1's 221, against 6× the negative pressure.
2. Bump `label_studio.model_version` in `config.yaml`, then re-run
   `03_predict.py --project 279511 --only-unannotated` so the 3,256 remaining
   tasks get the corrected scores and the queue stops surfacing CGI frames.
3. Give `Climbing` a different colour from `Unknown` in the labeling config.

Short term:

4. Masked loss → turn dropped/climbing/uncertain points into ignore regions.
5. Event-level split, plus a season-holdout number. Fix the stale docstrings.
6. Neighbour-distance-stratified recall in `evaluate()`.
7. Phase-stratified frame sampling for round 3 (1 auto / 4 teleop / 2 endgame),
   drawn from the gameplay portion of the video rather than the whole file.
   Endgame is ~5% of frames under uniform sampling but is where the plane
   assumption breaks.
8. Verify the **YOLO** robot-box dataset does *not* skip climbing robots. The
   climb detector is `box present + keypoint absent + near structure + endgame`,
   and it only works if the box model still sees them.

Later:

9. RoI-conditioned top-down keypoint. Pseudo-boxes from the box model are fine
   for training it — the crop window doesn't need to be accurate, and top-down
   pose training jitters boxes as augmentation anyway. This unblocks the
   restructure without any joint-labeled data.
10. Covariance output from the keypoint head, so the downstream Kalman filter
    gets a real per-observation **R** instead of a constant.
11. Uncertainty-selected round 3, layered over a permanently random val set.
