#!/usr/bin/env python3
"""
Label volve_raw.csv with ACTC rig modes and split it by well.

Usage:
    python 1_prepare_data/generate_labels.py

Every well gets one role:

    reference   F-10, F-4   training data: the head's fine-tuning files, the KNN
                            n-shots and the z-score statistics come only from these
    validation  F-9         for choosing settings (seed, window, training data)
    test        the other 10, scored once with the chosen head

No well has two roles, so the test score measures wells the classifier has never
seen and that no choice was tuned on.

Reads:
    data/volve_raw.csv               (from volve_to_csv.py)

Writes:
    data/volve_raw_labeled.csv       All labeled rows of every well, sorted by well
                                     then time, with well_id and label (ground truth)
    data/volve_drilling.csv          2,000-row n-shot: longest drilling run in the reference wells
    data/volve_not_drilling.csv      2,000-row n-shot: longest not-drilling run in the reference wells
    data/volve_inference.csv         The 10 test wells, sorted by well then time
    data/volve_validation.csv        The validation well (F-9)
    data/volve_quick_test.csv        First 1,000-row stretch of the validation well with at
                                     least 200 single-label windows of each class
    data/volve_zscore_stats.json     The wells' roles, and the reference wells' per-channel mean/std
    data/head/volve_head_{train,val}_<class>_<well>_<n>.csv
                                     Fine-tuning data for the Omega head: per class and
                                     reference well, 10,000 training rows and 2,000 rows the
                                     fine-tune uses to pick its checkpoint, in pieces of at
                                     most 1,000 rows spread over as many runs as possible.
                                     One piece per file, so no window crosses a run.

Sensor values are z-scored with the reference wells' statistics.

ACTC label mapping:
    drilling:      ACTC in {1, 2}        (Drilling, Reaming)
    not_drilling:  ACTC in {3, 4, 8, 9}  (Off Bottom, In Slips, Trip In Slips, Shut In)
    skipped:       anything else (-1, 0, 5, 19, 20, empty)

A run is a stretch of one well with one label and no gap over 60 s.
"""

import csv
import json
import math
import os
import sys
import time

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
RAW_FILE = os.path.join(DATA_DIR, "volve_raw.csv")

REFERENCE_WELLS = ("F-10", "F-4")  # same held-out pair as newton-drilling-demo
VALIDATION_WELLS = ("F-9",)

DRILLING_CODES = {"1", "1.0", "2", "2.0"}
NOT_DRILLING_CODES = {"3", "3.0", "4", "4.0", "8", "8.0", "9", "9.0"}
CHANNELS = ["BPOS", "DBTM", "FLWI", "HDTH", "HKLD", "ROP", "RPM", "SPPA", "WOB"]
SENSOR_COLUMNS = ["DATE_TIME"] + CHANNELS
LABELED_COLUMNS = ["DATE_TIME", "well_id"] + CHANNELS + ["label"]
CLASSES = ["drilling", "not_drilling"]
WELL, TS, VALUES, LABEL = range(4)  # a row is (well_id, DATE_TIME, 9 channel floats, label)

N_SHOT = 2000
QUICK_TEST = 1000
WINDOW = 64  # the jobs' window (atai.WINDOW)
MAX_GAP = 60  # seconds; larger gaps end a run
HEAD_TRAIN_ROWS = 10_000  # per class and reference well
HEAD_VAL_ROWS = 2_000     # per class and reference well
HEAD_MIN_RUN = 500        # shorter runs give the head too few windows
HEAD_PIECE = 1000         # at most this many rows from one run per file


def role(well_id: str) -> str:
    if well_id in REFERENCE_WELLS:
        return "reference"
    return "validation" if well_id in VALIDATION_WELLS else "test"


def label_for(actc: str) -> str:
    actc = actc.strip()
    if actc in DRILLING_CODES:
        return "drilling"
    if actc in NOT_DRILLING_CODES:
        return "not_drilling"
    return ""


def continues(a: tuple, b: tuple) -> bool:
    """b directly follows a in the same well's recording."""
    return a[WELL] == b[WELL] and 1 <= b[TS] - a[TS] <= MAX_GAP


def class_runs(rows: list) -> dict:
    """{class: [(start, end), ...]} longest first. rows are sorted by well, then time."""
    runs = {c: [] for c in CLASSES}
    start = 0
    for i in range(1, len(rows) + 1):
        if i < len(rows) and rows[i][LABEL] == rows[i - 1][LABEL] and continues(rows[i - 1], rows[i]):
            continue
        runs[rows[start][LABEL]].append((start, i))
        start = i
    for c in CLASSES:
        runs[c].sort(key=lambda r: r[1] - r[0], reverse=True)
    return runs


def head_split(ref: list, runs: dict) -> dict:
    """{(split, class, well): [(start, end), ...]} for the head's training and validation files.

    Every run of at least HEAD_MIN_RUN rows is cut into pieces of at most HEAD_PIECE rows.
    Pieces are taken round-robin: the first piece of every run (longest run first), then
    the second piece of every run, and so on. Training takes pieces until HEAD_TRAIN_ROWS,
    validation the next ones until HEAD_VAL_ROWS. So both draw from as many runs as
    possible, and validation mostly from runs training didn't use.
    """
    out = {}
    for c in CLASSES:
        for well in REFERENCE_WELLS:
            mine = [(s, e) for s, e in runs[c] if ref[s][WELL] == well and e - s >= HEAD_MIN_RUN]
            pieces, k = [], 0
            while True:
                layer = [(s + k * HEAD_PIECE, min(e, s + (k + 1) * HEAD_PIECE)) for s, e in mine]
                layer = [(a, b) for a, b in layer if b - a >= HEAD_MIN_RUN]
                if not layer:
                    break
                pieces += layer
                k += 1
            train, val = [], []
            for piece in pieces:
                if sum(e - s for s, e in train) < HEAD_TRAIN_ROWS:
                    train.append(piece)
                elif sum(e - s for s, e in val) < HEAD_VAL_ROWS:
                    val.append(piece)
            out[("train", c, well)], out[("val", c, well)] = train, val
    return out


def mixed_stretch(rows: list, n: int, window: int, min_windows: int) -> int:
    """Start of the first n-row stretch of one recording holding at least min_windows
    single-label windows of each class (the windows an evaluation can score)."""
    size = len(rows)
    brk = [0] * size   # 1 where row i doesn't continue row i-1
    chg = [0] * size   # 1 where row i breaks or changes label
    for i in range(1, size):
        brk[i] = 0 if continues(rows[i - 1], rows[i]) else 1
        chg[i] = 1 if brk[i] or rows[i][LABEL] != rows[i - 1][LABEL] else 0
    pb, pc = [0] * (size + 1), [0] * (size + 1)
    for i in range(size):
        pb[i + 1], pc[i + 1] = pb[i] + brk[i], pc[i] + chg[i]
    # pd[j] / pn[j]: single-label drilling / not-drilling windows starting before row j
    pd, pn = [0] * (size + 1), [0] * (size + 1)
    for j in range(size):
        ok = j + window <= size and pc[j + window] - pc[j + 1] == 0
        pd[j + 1] = pd[j] + (ok and rows[j][LABEL] == "drilling")
        pn[j + 1] = pn[j] + (ok and rows[j][LABEL] == "not_drilling")
    for s in range(0, size - n + 1):
        if pb[s + n] - pb[s + 1] == 0:
            last = s + n - window + 1
            if pd[last] - pd[s] >= min_windows and pn[last] - pn[s] >= min_windows:
                return s
    sys.exit(f"No {n}-row stretch with {min_windows} windows of each class.")


def zscore_stats(rows: list) -> tuple:
    means, stds = {}, {}
    for k, c in enumerate(CHANNELS):
        xs = [r[VALUES][k] for r in rows]
        m = sum(xs) / len(xs)
        s = math.sqrt(max(0.0, sum(x * x for x in xs) / len(xs) - m * m))
        means[c], stds[c] = m, (s if s >= 1e-12 else 1.0)
    return means, stds


def write_csv(path: str, rows: list, means: dict, stds: dict, labeled: bool = False, quiet: bool = False) -> None:
    """DATE_TIME + 9 z-scored channels; labeled files also carry well_id and label."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(LABELED_COLUMNS if labeled else SENSOR_COLUMNS)
        for r in rows:
            z = [f"{(v - means[c]) / stds[c]:.6f}" for c, v in zip(CHANNELS, r[VALUES])]
            w.writerow([r[TS], r[WELL], *z, r[LABEL]] if labeled else [r[TS], *z])
    if not quiet:
        print(f"  {os.path.basename(path):<28} {len(rows):>10,} rows  {os.path.getsize(path) / 1024**2:>8.1f} MB")


def main() -> None:
    if not os.path.exists(RAW_FILE):
        sys.exit(f"{RAW_FILE} not found. Run python 1_prepare_data/volve_to_csv.py first.")

    t0 = time.time()
    rows, skipped = [], 0
    with open(RAW_FILE) as f:
        reader = csv.DictReader(f)
        if "well_id" not in (reader.fieldnames or []):
            sys.exit("volve_raw.csv has no well_id column. Rerun python 1_prepare_data/volve_to_csv.py.")
        for r in reader:
            label = label_for(r.get("ACTC", ""))
            if label:
                rows.append((r["well_id"], int(r["DATE_TIME"]), tuple(float(r[c]) for c in CHANNELS), label))
            else:
                skipped += 1
    rows.sort(key=lambda r: (r[WELL], r[TS]))
    print(f"Labeled {len(rows):,} rows, skipped {skipped:,} with no usable ACTC ({time.time() - t0:.0f} s)\n")

    counts = {}
    for r in rows:
        counts.setdefault(r[WELL], {c: 0 for c in CLASSES})[r[LABEL]] += 1
    print(f"{'well':<10} {'role':<10} {'drilling':>10} {'not_drilling':>13}")
    order = ("reference", "validation", "test")
    for w in sorted(counts, key=lambda w: (order.index(role(w)), w)):
        print(f"{w:<10} {role(w):<10} "
              f"{counts[w]['drilling']:>10,} {counts[w]['not_drilling']:>13,}")
    print()

    ref = [r for r in rows if role(r[WELL]) == "reference"]
    val = [r for r in rows if role(r[WELL]) == "validation"]
    test = [r for r in rows if role(r[WELL]) == "test"]
    if not ref:
        sys.exit(f"No rows from the reference wells {REFERENCE_WELLS}.")

    means, stds = zscore_stats(ref)
    with open(os.path.join(DATA_DIR, "volve_zscore_stats.json"), "w") as f:
        json.dump({"reference_wells": list(REFERENCE_WELLS), "validation_wells": list(VALIDATION_WELLS),
                   "test_wells": sorted({r[WELL] for r in test}), "n_rows": len(ref),
                   "mean": means, "std": stds}, f, indent=2)

    runs = class_runs(ref)
    for c in CLASSES:
        if not runs[c] or runs[c][0][1] - runs[c][0][0] < N_SHOT:
            sys.exit(f"Reference wells have no {c} run of {N_SHOT} rows.")

    print("Writing (sensor values z-scored with the reference wells' statistics):")
    write_csv(os.path.join(DATA_DIR, "volve_raw_labeled.csv"), rows, means, stds, labeled=True)
    for c in CLASSES:
        s, _ = runs[c][0]
        write_csv(os.path.join(DATA_DIR, f"volve_{c}.csv"), ref[s:s + N_SHOT], means, stds)
    write_csv(os.path.join(DATA_DIR, "volve_inference.csv"), test, means, stds)
    write_csv(os.path.join(DATA_DIR, "volve_validation.csv"), val, means, stds)
    q = mixed_stretch(val, QUICK_TEST, WINDOW, min_windows=200)
    write_csv(os.path.join(DATA_DIR, "volve_quick_test.csv"), val[q:q + QUICK_TEST], means, stds)

    head_dir = os.path.join(DATA_DIR, "head")
    os.makedirs(head_dir, exist_ok=True)
    for old in os.listdir(head_dir):
        if old.startswith("volve_head_") and old.endswith(".csv"):
            os.remove(os.path.join(head_dir, old))
    print("\nHead fine-tuning files (data/head/):")
    for (split, c, well), spans in head_split(ref, runs).items():
        for n, (s, e) in enumerate(spans):
            write_csv(os.path.join(head_dir, f"volve_head_{split}_{c}_{well}_{n}.csv"), ref[s:e], means, stds, quiet=True)
        print(f"  {split:<5} {c:<12} {well:<5} {sum(e - s for s, e in spans):>6,} rows in {len(spans)} files")

    print("\nNext: python 2_upload/upload_files.py")


if __name__ == "__main__":
    main()
