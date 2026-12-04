"""Pipelines: each script chains several modules' run/ steps end to end. Outputs that belong
to a module still go to that module's data/; what only a pipeline makes goes to pipelines/data/.

Run from the repo root with the project venv:
    .venv\\Scripts\\python -m pipelines.run.match_grid <match_key>

match_grid     -- one match from TBA's video to a 2x2 grid video: broadcast + homography,
                  raw YOLO pose, cleaned tracks + OCR names, robots on the field diagram
field_diagram  -- the 2026 REBUILT top-down field drawing match_grid's field panel uses
match_angles   -- a match's non-broadcast camera angles (pipelines/data/multiview.json): phases,
                  homography, YOLO tracks + OCR per angle, and each angle's clock offset from the
                  broadcast; run after match_grid has done the broadcast
"""
