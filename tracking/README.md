# tracking

Converts per-frame field-coordinate detections into continuous, stable robot
trajectories across a match. This is the first match-analysis pipeline — the
training pipelines (hrnet/, yolo/) and calibration pipeline (homography/) are
prerequisites.

## Inputs

- Match video (single main camera — side cameras are too shallow for reliable
  field-coordinate accuracy)
- Homography profile from `homography/data/profiles/<match>_layout.json`
- Trained HRNet checkpoint (`hrnet/data/frc/checkpoints/best.pt`)
- Trained YOLO checkpoint (`yolo/data/runs/.../best.pt`) — optional, for bbox
  crop refinement if bare HRNet localization proves insufficient

## Pipeline

`pipeline/01_extract.py` — run HRNet on every frame of the main-camera crop,
apply the homography to convert heatmap peaks to field (x, y) in inches.
Output: `data/<match>_detections.jsonl`, one line per frame:
`{frame, t_sec, blue: [{x, y, conf}], red: [{x, y, conf}]}`

`pipeline/02_track.py` — assign stable track IDs across frames using
per-alliance Hungarian matching on Euclidean field distance, with EMA position
smoothing and first-order velocity estimation to survive short occlusions. Track
birth after N consecutive unmatched frames, death after M missed frames.
Output: `data/<match>_tracks.jsonl` — same schema but each detection carries a
`track_id` that is stable across the match.

## Viz

`viz/01_field_view.py` — topdown overlay of raw (untracked) detections from
01_extract output. Use to verify homography + model quality before tracking.

`viz/02_track_view.py` — topdown overlay with track trails and IDs. Primary QA
tool: look for tracks that split, merge, or jump — each indicates a matching
failure worth tuning for.

## Design notes

- Track only from the main camera. The bot_left/bot_right cameras have shallow
  viewing angles; homography reprojection error at those angles can place a
  robot several feet off its true position.
- Alliance color from HRNet (blue/red channels) limits each alliance's matching
  problem to at most 3 robots, which keeps the assignment problem trivial.
- Team number assignment is handled separately in robot_id/ — this module only
  produces anonymous track IDs.
- EMA alpha and birth/death thresholds will need tuning on real match data.
  Start with α=0.3, birth=3, death=8 and adjust from there.
