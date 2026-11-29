#!/usr/bin/env python3
"""
Step 4 — Upload manifest frames to a Label Studio project as tasks.

Reads manifest.jsonl, keeps records for which --filter evaluates truthy, and
imports the survivors as Label Studio tasks in chunks.

Dedupes against the project itself: fetches every existing task's data.image
URL (task_only fields, only_annotated=False — cheap, no annotation payload)
and skips records already present. This is the source of truth rather than
an offline log, so it stays correct if tasks are deleted/re-imported outside
this script (an offline log would go stale the moment that happens).

--filter is a Python boolean expression evaluated against each record with
its fields bound as local names: url, match_key, event_key, year,
week_label, event_type, comp_level, country, state_prov, box, split,
frame_idx, seconds_from_start, seconds_until_end, total_duration, batch_id.
Omit it to upload every record.

Usage:
    python 04_upload.py --project 279385
    python 04_upload.py --project 279385 --filter "year == 2026 and not split"
    python 04_upload.py --project 279385 --filter "comp_level == 'qm' and state_prov == 'MO'" --dry-run
"""

import argparse
import json
import os
import pathlib
import sys

import dotenv
import yaml

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "hrnet"))  # ls_ext.py lives there
from ls_ext import LabelStudioClient

dotenv.load_dotenv(ROOT / "hrnet" / ".env")

CFG           = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
MANIFEST_PATH = HERE / CFG.get("manifest_file", "manifest.jsonl")

LS_URL = "https://app.humansignal.com"
CHUNK  = 250  # Label Studio's per-request import limit


def fetch_existing_urls(ls: LabelStudioClient, project: int) -> set:
    urls = set()
    for task in ls.tasks.list(project=project, only_annotated=False,
                              fields="task_only", page_size=500):
        url = task.data.get("image")
        if url:
            urls.add(url)
    return urls


def load_manifest(path: pathlib.Path) -> list:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def matches_filter(record: dict, expr: str) -> bool:
    if expr is None:
        return True
    try:
        return bool(eval(expr, {"__builtins__": {}}, record))
    except NameError as exc:
        sys.exit(f"[error] --filter referenced an unknown field: {exc}")


def dedupe(records: list) -> list:
    """
    03_run.py can append duplicate manifest lines if it's killed between
    writing records and marking a match completed (see its docstring). It
    doesn't record view_name (deliberately -- see _extract_and_upload_view),
    so (match_key, frame_idx, box) stands in for (match_key, view, frame_idx)
    as the dedupe key: different views of the same instant have different
    crop boxes.
    """
    seen: set = set()
    out = []
    for r in records:
        key = (r["match_key"], r["frame_idx"], tuple(r["box"]))
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--project", type=int, required=True, help="Label Studio project ID")
    ap.add_argument("--filter", default=None,
                    help="Python boolean expression evaluated against each manifest record")
    ap.add_argument("--dedupe", dest="dedupe", action="store_true", default=True,
                    help="drop duplicate (match_key, frame_idx, box) rows (default: on)")
    ap.add_argument("--no-dedupe", dest="dedupe", action="store_false")
    ap.add_argument("--limit", type=int, default=None, help="cap the number of NEW tasks uploaded")
    ap.add_argument("--reupload", action="store_true",
                    help="skip the existing-tasks fetch and re-import matches anyway")
    ap.add_argument("--dry-run", action="store_true",
                    help="show what would be uploaded without importing anything")
    args = ap.parse_args()

    if not MANIFEST_PATH.exists():
        sys.exit(f"[error] {MANIFEST_PATH} not found — run 03_run.py first")

    ls_key = os.environ.get("LS_API_KEY", "")
    if not ls_key:
        sys.exit("[error] LS_API_KEY not set in environment (hrnet/.env)")
    ls = LabelStudioClient(base_url=LS_URL, api_key=ls_key)

    records = load_manifest(MANIFEST_PATH)
    print(f"Loaded {len(records)} records from {MANIFEST_PATH.name}")

    selected = [r for r in records if matches_filter(r, args.filter)]
    print(f"Filter matched {len(selected)} records")

    if args.dedupe:
        deduped = dedupe(selected)
        if len(deduped) != len(selected):
            print(f"Deduped {len(selected) - len(deduped)} repeat rows -> {len(deduped)}")
        selected = deduped

    if not args.reupload:
        print(f"Fetching existing tasks from project {args.project}...")
        already = fetch_existing_urls(ls, args.project)
        before  = len(selected)
        selected = [r for r in selected if r["url"] not in already]
        print(f"Project already has {len(already)} tasks — "
              f"skipped {before - len(selected)} already present")

    if args.limit is not None:
        selected = selected[:args.limit]
        print(f"Limited to {len(selected)} new records")

    if not selected:
        sys.exit(f"Nothing new to upload — up to date with project {args.project}.")

    tasks = [{"data": {**r, "image": r["url"]}} for r in selected]

    if args.dry_run:
        print(f"\n[dry-run] would import {len(tasks)} tasks into project {args.project}")
        for r in selected[:5]:
            print(f"          {r['match_key']} frame {r['frame_idx']}  {r['url']}")
        return

    imported = 0
    for i in range(0, len(tasks), CHUNK):
        chunk = tasks[i : i + CHUNK]
        ls.projects.import_tasks(id=args.project, request=chunk)
        imported += len(chunk)
        print(f"  imported {imported}/{len(tasks)}")

    print(f"\nDone. Imported {imported} new tasks into project {args.project}")


if __name__ == "__main__":
    main()
