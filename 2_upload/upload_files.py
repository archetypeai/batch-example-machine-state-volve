#!/usr/bin/env python3
"""
Upload the CSVs the jobs read. A file's name becomes its platform file id.

    python 2_upload/upload_files.py            # head files, n-shots, quick test, validation (~20 MB)
    python 2_upload/upload_files.py --full     # also volve_inference.csv, the test wells (0.5 GB)
    python 2_upload/upload_files.py data/x.csv # specific files

Flow per file (multipart, so any size works):
    POST /files/uploads/initiate          -> presigned part URLs
    PUT  each part                        -> part tokens
    POST /files/uploads/{id}/complete

A name that already exists returns 409. If the platform's copy has the same size it is
skipped. If the size differs, the local file has changed since it was uploaded and jobs
would read the old copy: the script stops, and --replace deletes the old copy and
uploads again. A copy that never finished uploading can't be read by jobs or deleted;
the script stops and says so.
"""

import argparse
import os
import sys

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import atai  # noqa: E402
from background import add_background_flag, maybe_detach  # noqa: E402

DEFAULT_FILES = ([atai.HEAD_DIR / name for split in ("train", "val") for name, _ in atai.head_files(split)]
                 + [atai.DATA_DIR / n for n in atai.NSHOT_FILES.values()]
                 + [atai.DATA_DIR / "volve_quick_test.csv", atai.DATA_DIR / "volve_validation.csv"])
FULL_FILE = atai.DATA_DIR / "volve_inference.csv"


def upload(path, replace: bool = False) -> None:
    name, size = os.path.basename(path), os.path.getsize(path)
    print(f"  {name} ({size / 1024**2:.1f} MB) ... ", end="", flush=True)
    r = atai.post("/files/uploads/initiate", {"filename": name, "file_type": "text/csv", "num_bytes": size})
    if r.status_code == 409:
        existing = next((f for f in atai.list_all("/files") if f.get("file_id") == name), {})
        if existing.get("file_status") == "FILE_STATUS_UPLOADING":
            sys.exit(f"\n{name} exists on the platform but never finished uploading "
                     f"({existing.get('file_uid')}); jobs can't read it. Rename the local file and upload again.")
        if existing.get("num_bytes") == size:
            print("already uploaded, skipping")
            return
        if not replace:
            sys.exit(f"\n{name} on the platform is {existing.get('num_bytes')} bytes, the local file {size}: "
                     f"it changed since it was uploaded. Rerun with --replace to upload the new version.")
        d = requests.delete(f"{atai.BASE}/files/{existing['file_uid']}", headers=atai.AUTH, timeout=60)
        d.raise_for_status()
        print("replacing ... ", end="", flush=True)
        r = atai.post("/files/uploads/initiate", {"filename": name, "file_type": "text/csv", "num_bytes": size})
    r.raise_for_status()
    init = r.json()
    parts = []
    try:
        with open(path, "rb") as f:
            for part in init["parts"]:
                f.seek(part["offset"])
                put = requests.put(part["url"], data=f.read(part["length"]), timeout=600)
                put.raise_for_status()
                parts.append({"part_number": part["part_number"], "part_token": put.headers.get("ETag", "").strip('"')})
                if len(init["parts"]) > 1:
                    print(f"{len(parts)}/{len(init['parts'])} ", end="", flush=True)
    except BaseException:
        atai.post(f"/files/uploads/{init['upload_id']}/abort")  # don't leave the name stuck mid-upload
        raise
    atai.post(f"/files/uploads/{init['upload_id']}/complete", {"parts": parts}).raise_for_status()
    print("done")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="*", help="CSV paths (default: head files, n-shots, quick test)")
    ap.add_argument("--full", action="store_true", help="also upload volve_inference.csv (the test wells)")
    ap.add_argument("--replace", action="store_true", help="replace platform copies whose size differs")
    add_background_flag(ap, default_log="outputs/logs/upload.log")
    args = ap.parse_args()
    maybe_detach(args)

    paths = args.files or DEFAULT_FILES + ([FULL_FILE] if args.full else [])
    for p in paths:
        atai.check_columns(p)
    print(f"Uploading {len(paths)} files to {atai.BASE}")
    for p in paths:
        upload(p, args.replace)
    print("Next: python 3_fine_tune/create_fine_tune_job.py")


if __name__ == "__main__":
    main()
