# robot_id

Maps anonymous track IDs (from tracking/) to specific FRC team numbers. This
is a separate, harder problem from tracking — it involves reading bumper numbers
from video and/or matching robot silhouettes across matches at the same event.

Intentionally decoupled from tracking/ so that tracking can produce usable
anonymous trajectories even before robot identity is solved.

## Inputs

- Match video
- `tracking/data/<match>_tracks.jsonl` — stable track IDs to label
- TBA API data — provides the team list for a given match (6 teams), which
  constrains the search space
- Optionally: other matches from the same event (for cross-match shape matching)

## Approaches (to be explored)

**OCR on bumper numbers** — crop the robot region from frames where a robot is
facing the camera, run OCR to read the 4-digit team number off the bumper. Main
challenges: bumpers are often partially occluded, angled, or in motion blur.
Confidence must be aggregated across many frames before committing a label.

**Robot shape fingerprinting** — robots at an event are distinct mechanical
objects. A robot's silhouette/bounding-box aspect ratio, size, and color pattern
tend to be consistent within an event. Useful as a cross-match consistency check
even when OCR fails.

**Manual labeling fallback** — for cases where automated methods are
low-confidence, a UI to show the user track snippets and ask for confirmation.
The tracking/ viz tools can assist here.

## Pipeline

`pipeline/01_crop.py` — for each track ID, extract frame crops where the robot
is likely facing the camera (heuristic: near alliance wall at match start, or
slow-moving facing toward/away from scoring structure).

`pipeline/02_ocr.py` — run OCR (e.g. EasyOCR or Tesseract) over crops, filter
candidates to 4-digit numbers within the known team list for that match, and
aggregate confidence across frames.

`pipeline/03_label.py` — merge OCR results with any shape-matching signals,
apply the TBA team list constraint, and produce a final `track_id → team_number`
mapping. Flag low-confidence assignments for manual review.
Output: `data/<match>_labels.json`

## Viz

`viz/02_ocr_view.py` — feeds from 02_ocr output. Show each track's crop
candidates alongside the OCR read and confidence. Makes it easy to spot
where OCR is failing and why.

## Design notes

- Always constrain to the 6 teams in the match from TBA — no need to search the
  full team registry.
- Bumper numbers are most readable at match start (robots stationary in alliance
  stations) and during slow periods. Prioritize those frame windows.
- Cross-match shape matching at the same event can provide a strong prior:
  if the same robot shape was labeled team 1234 in the previous match, it is
  very likely team 1234 in this match too.
- Output confidence per assignment so downstream consumers can decide whether
  to use auto-labels or wait for manual confirmation.
