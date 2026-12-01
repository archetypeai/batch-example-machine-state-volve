#!/usr/bin/env python3
"""
Step 1: Convert the Volve WITSML release to one raw CSV.

Usage:
    python 1_prepare_data/volve_to_csv.py --input "~/Downloads/WITSML Realtime drilling data"

Reads:  the unzipped "WITSML Realtime drilling data" folder
        (default: data/volve/WITSML Realtime drilling data/)
Output: data/volve_raw.csv: DATE_TIME, well_id, 9 sensor channels, ACTC; one row
        per well and second, rows with all 9 channels only, sorted by well then time.
"""

import argparse
import csv
import glob
import os
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
VOLVE_DIR = os.path.join(DATA_DIR, "volve", "WITSML Realtime drilling data")
OUTPUT_FILE = os.path.join(DATA_DIR, "volve_raw.csv")

NS = {"w": "http://www.witsml.org/schemas/1series"}

CHANNEL_MAP = {
    "BPOS": "BPOS",
    "DBTM": "DBTM",
    "TFLO": "FLWI",
    "DMEA": "HDTH",
    "HKLD": "HKLD",
    "ROP": "ROP",
    "RPM": "RPM",
    "SPPA": "SPPA",
    "SWOB": "WOB",
}

LABEL_CHANNEL = "ACTC"
REQUIRED_MNEMONICS = set(CHANNEL_MAP.keys())
# well_id is the well name (F-10, F-4, ...). Wells record at overlapping times,
# so runs and windows must never cross a well_id change.
OUTPUT_COLUMNS = ["DATE_TIME", "well_id", "BPOS", "DBTM", "FLWI", "HDTH", "HKLD", "ROP", "RPM", "SPPA", "WOB", "ACTC"]


def parse_witsml_log(xml_path: str) -> list:
    """Parse a WITSML XML log file. Returns list of row dicts or empty list."""
    try:
        tree = ET.parse(xml_path)
    except ET.ParseError:
        return []

    root = tree.getroot()
    log_data = root.find(".//w:logData", NS)
    if log_data is None:
        return []

    mnem_list_el = log_data.find("w:mnemonicList", NS)
    if mnem_list_el is None or mnem_list_el.text is None:
        return []

    mnemonics = mnem_list_el.text.split(",")
    mnem_set = set(mnemonics)
    if len(REQUIRED_MNEMONICS & mnem_set) < 5:
        return []

    idx_map = {}
    for i, m in enumerate(mnemonics):
        if m in CHANNEL_MAP or m == "TIME" or m == LABEL_CHANNEL:
            idx_map[m] = i

    if "TIME" not in idx_map:
        return []

    rows = []
    for data_el in log_data.findall("w:data", NS):
        if data_el.text is None:
            continue
        values = data_el.text.split(",")
        row = {}

        time_str = values[idx_map["TIME"]] if idx_map["TIME"] < len(values) else ""
        if not time_str:
            continue
        try:
            dt = datetime.fromisoformat(time_str.replace("Z", "+00:00"))
            row["DATE_TIME"] = int(dt.timestamp())
        except (ValueError, OSError):
            continue

        has_data = False
        for volve_mnem, slb_col in CHANNEL_MAP.items():
            if volve_mnem in idx_map and idx_map[volve_mnem] < len(values):
                val = values[idx_map[volve_mnem]]
                if val:
                    try:
                        row[slb_col] = f"{float(val)}"
                    except ValueError:
                        row[slb_col] = ""
                        continue
                    has_data = True
                else:
                    row[slb_col] = ""
            else:
                row[slb_col] = ""

        if LABEL_CHANNEL in idx_map and idx_map[LABEL_CHANNEL] < len(values):
            row["ACTC"] = values[idx_map[LABEL_CHANNEL]]
        else:
            row["ACTC"] = ""

        if has_data:
            rows.append(row)

    return rows


def row_is_complete(row: dict) -> bool:
    """Check if a row has all 9 sensor values (non-empty)."""
    # Skip DATE_TIME (first), well_id (added later), and ACTC (last)
    for col in ["BPOS", "DBTM", "FLWI", "HDTH", "HKLD", "ROP", "RPM", "SPPA", "WOB"]:
        if not row.get(col, ""):
            return False
    return True


def well_name(dir_name: str) -> str:
    """'Norway-StatoilHydro-15_$47$_9-F-10' -> 'F-10'."""
    return dir_name.rsplit("9-", 1)[-1]


def main():
    ap = argparse.ArgumentParser(description="Convert the Volve WITSML release to one CSV.")
    ap.add_argument("--input", default=VOLVE_DIR,
                    help="unzipped 'WITSML Realtime drilling data' folder (default: %(default)s)")
    ap.add_argument("--output", default=OUTPUT_FILE, help="default: %(default)s")
    args = ap.parse_args()
    args.input = os.path.expanduser(args.input)
    if not os.path.isdir(args.input):
        sys.exit(f"{args.input} not found. Download and unzip the WITSML release first (README §2).")

    well_dirs = sorted(d for d in glob.glob(os.path.join(args.input, "*")) if os.path.isdir(d))
    print(f"Found {len(well_dirs)} well folders in {args.input}\n")
    t0 = time.time()

    # Rows per well folder; timestamps deduplicated within each folder.
    by_dir = {}
    for well_dir in well_dirs:
        log_files = [f for f in sorted(glob.glob(os.path.join(well_dir, "**", "*.xml"), recursive=True))
                     if "/log/" in f]
        rows = {}
        for xml_path in log_files:
            for row in parse_witsml_log(xml_path):
                if row_is_complete(row):
                    rows.setdefault(row["DATE_TIME"], row)
        if rows:
            by_dir[os.path.basename(well_dir)] = rows

    # Some wells appear under two folder names (e.g. NA-NA-15_$47$_9-F-5 holds a
    # partial copy of Norway-StatoilHydro-15_$47$_9-F-5). Merge them by well name;
    # on a shared timestamp the larger folder's row wins.
    wells = {}
    for d in sorted(by_dir, key=lambda d: len(by_dir[d]), reverse=True):
        merged = wells.setdefault(well_name(d), {})
        before = len(merged)
        for ts, row in by_dir[d].items():
            merged.setdefault(ts, row)
        print(f"  {d}: {len(by_dir[d]):,} complete rows -> {well_name(d)} (+{len(merged) - before:,} new)")

    all_rows = []
    for w in sorted(wells):
        for ts in sorted(wells[w]):
            wells[w][ts]["well_id"] = w
            all_rows.append(wells[w][ts])
    print(f"\n  {len(wells)} wells, {len(all_rows):,} rows ({time.time() - t0:.0f} s)")

    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for row in all_rows:
            writer.writerow({col: row.get(col, "") for col in OUTPUT_COLUMNS})
    print(f"  wrote {args.output} ({os.path.getsize(args.output) / 1024**3:.2f} GB)")
    print("\nNext: python 1_prepare_data/generate_labels.py")


if __name__ == "__main__":
    main()
