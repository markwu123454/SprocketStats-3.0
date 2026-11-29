#!/usr/bin/env python3
"""
Test the trained camera-view YOLO detector (yolo/pipeline/01_pull_views.py +
02_train.py --config config_views.yaml) against match1-10, the same set used
to evaluate 00_split_views.py and motion_corr_split.py -- see
homography/docs/view_split_approaches.md and conversation history for what
each match is meant to stress:
  1,2,4,6,10  typical 2026 events (2 is higher quality)
  3           2025, mid-match layout shift for endgame (~25s)
  5           2024
  7,8         Texas district 2026, no border between views (8's video also
              starts ~4s into the match -- a data bug, not a layout one)
  9           2026, single view -- no split expected

Unlike the two heuristic splitters, this needs no temporal accumulation --
inference runs on ONE frame. Samples a few frames per match (not just one)
since a single frame could land on a transient occluder.

Usage
-----
  python homography/experiments/yolo_split_test.py --model yolo/data/views_runs/view_detection2/weights/best.pt
  python homography/experiments/yolo_split_test.py --model ... --videos match3.mp4 match8.mp4
"""
import argparse, json, pathlib, sys
import cv2

_REPO_ROOT = pathlib.Path(__file__).parent.parent.parent
_OUT_DIR = pathlib.Path(__file__).parent / "out"

DEFAULT_VIDEOS = [f"match{i}.mp4" for i in range(1, 11)]
N_FRAMES_PER_MATCH = 4  # spread across the middle of the match


def sample_frames(video_path: pathlib.Path, n: int, start_frac=0.25, end_frac=0.75):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        sys.exit(f"[error] cannot open {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    lo, hi = int(total * start_frac), int(total * end_frac)
    step = max(1, (hi - lo) // max(1, n - 1))
    idxs = list(range(lo, hi + 1, step))[:n]
    frames = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok:
            frames.append((idx, frame))
    cap.release()
    return frames


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--videos", nargs="*", default=DEFAULT_VIDEOS)
    ap.add_argument("--n-frames", type=int, default=N_FRAMES_PER_MATCH)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=1280)
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.model)

    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}

    for vid_name in args.videos:
        vid_path = _REPO_ROOT / vid_name
        if not vid_path.exists():
            print(f"[skip] {vid_name} not found", file=sys.stderr)
            continue
        frames = sample_frames(vid_path, args.n_frames)
        if not frames:
            print(f"[skip] {vid_name}: no frames read", file=sys.stderr)
            continue

        match_results = []
        panels = []
        for idx, frame in frames:
            res = model.predict(frame, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
            boxes = [[round(v) for v in b] for b in res.boxes.xyxy.cpu().numpy().tolist()]
            confs = [round(c, 3) for c in res.boxes.conf.cpu().numpy().tolist()]
            match_results.append({"frame": idx, "boxes": boxes, "confs": confs})

            vis = frame.copy()
            for box, c in zip(boxes, confs):
                x0, y0, x1, y1 = box
                cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 230, 0), 2)
                cv2.putText(vis, f"{c:.2f}", (x0 + 6, y0 + 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 230, 0), 2, cv2.LINE_AA)
            cv2.putText(vis, f"frame {idx}  n={len(boxes)}", (8, vis.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
            panels.append(cv2.resize(vis, (vis.shape[1] // 2, vis.shape[0] // 2)))

        stem = vid_path.stem
        n_boxes = [len(r["boxes"]) for r in match_results]
        print(f"[{stem}] box counts across {len(frames)} sampled frames: {n_boxes}", file=sys.stderr)

        grid = cv2.hconcat(panels) if len(panels) <= 4 else cv2.vconcat(
            [cv2.hconcat(panels[:len(panels)//2]), cv2.hconcat(panels[len(panels)//2:])])
        out_img = _OUT_DIR / f"{stem}_yolo.jpg"
        cv2.imwrite(str(out_img), grid)

        summary[stem] = {"box_counts": n_boxes, "frames": match_results}

    out_json = _OUT_DIR / "yolo_split_test_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"[done] summary -> {out_json}", file=sys.stderr)


if __name__ == "__main__":
    main()
