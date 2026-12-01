#!/usr/bin/env python3
"""
Score a Machine State job's predictions against the ACTC ground truth.

    python 5_evaluate/evaluate_results.py                          # quick test, head
    python 5_evaluate/evaluate_results.py --input validation       # validation well F-9
    python 5_evaluate/evaluate_results.py --input test             # the 10 test wells
    python 5_evaluate/evaluate_results.py --tag s1 [--input ...]   # the head saved with --tag s1
    python 5_evaluate/evaluate_results.py --knn                    # the KNN baseline run
    python 5_evaluate/evaluate_results.py --compare [--input ...]  # head vs KNN side by side
    python 5_evaluate/evaluate_results.py --job job_... [--input ...]

The output has one `timestamp,Prediction` row per window, where timestamp is the
window's first row. Window k covers input rows [k*step, k*step + window), so each
prediction is matched to its rows by position, and the timestamp is checked.

Ground truth comes from data/volve_raw_labeled.csv. A window is scored only if all its
rows are from one well and carry one label; windows across a well change or a label
change are skipped and counted.
"""

import argparse
import csv
import io
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import atai  # noqa: E402

INPUTS = {"quick": "volve_quick_test.csv", "validation": "volve_validation.csv", "test": "volve_inference.csv"}


def input_rows(run: str) -> list:
    """(timestamp, well, label) for every row of the job's input file, in file order."""
    with open(atai.DATA_DIR / "volve_zscore_stats.json") as f:
        wells = set(json.load(f)["test_wells" if run == "test" else "validation_wells"])
    with open(atai.DATA_DIR / "volve_raw_labeled.csv") as f:
        rows = [(r["DATE_TIME"], r["well_id"], r["label"])
                for r in csv.DictReader(f) if r["well_id"] in wells]
    if run != "quick":
        return rows
    with open(atai.DATA_DIR / INPUTS["quick"]) as f:
        quick = [r["DATE_TIME"] for r in csv.DictReader(f)]
    for i, r in enumerate(rows):  # the quick test is a stretch of the validation well
        if r[0] == quick[0] and [x[0] for x in rows[i:i + len(quick)]] == quick:
            return rows[i:i + len(quick)]
    sys.exit("The quick test's rows aren't in volve_raw_labeled.csv. Rerun 1_prepare_data/generate_labels.py.")


def predictions(job_id: str) -> list:
    """(timestamp, prediction) for every window, in output order.

    A long output repeats its header row about every 475K rows (once per chunk the
    platform appends), so header rows inside the data are skipped."""
    out = []
    for o in atai.list_all(f"/batch/jobs/{job_id}/outputs"):
        for r in csv.DictReader(io.StringIO(atai.fetch_ref(o["data"]["ref"]))):
            if r["Prediction"] == "Prediction":
                continue
            ts = r.get("timestamp") or r.get(atai.TIMESTAMP)
            out.append((ts.split(".")[0], r["Prediction"]))
    return out


def evaluate(job_id: str, run: str, step: int, window: int) -> dict:
    rows = input_rows(run)
    preds = predictions(job_id)
    expected = (len(rows) - window) // step + 1
    if len(preds) != expected:
        print(f"  [warn] {len(preds):,} predictions, expected {expected:,} "
              f"for {len(rows):,} rows at window {window}, step {step}")
    cm = {a: {p: 0 for p in atai.CLASSES} for a in atai.CLASSES}
    skipped = mismatched = 0
    for k, (ts, pred) in enumerate(preds):
        win = rows[k * step:k * step + window]
        if len(win) < window or win[0][0] != ts:
            mismatched += 1
            continue
        if len({w for _, w, _ in win}) > 1 or len({lab for _, _, lab in win}) > 1:
            skipped += 1
            continue
        cm[win[0][2]][pred] += 1
    if mismatched:
        sys.exit(f"{mismatched:,} of {len(preds):,} predictions don't line up with their input rows "
                 f"(window {window}, step {step}). First output timestamp: {preds[0][0]}, "
                 f"first input row: {rows[0][0]}.")
    return {"cm": cm, "windows": len(preds), "skipped": skipped}


def report(label: str, res: dict) -> None:
    cm = res["cm"]
    total = sum(sum(r.values()) for r in cm.values())
    correct = sum(cm[c][c] for c in atai.CLASSES)
    print(f"\n{label}: {res['windows']:,} windows, {total:,} scored "
          f"({res['skipped']:,} span a well or label change)")
    if not total:
        return
    print(f"  accuracy {correct / total:.1%}")
    print("  " + "actual / predicted".ljust(20) + "".join(f"{c:>14}" for c in atai.CLASSES))
    for a in atai.CLASSES:
        print(f"  {a:<20}" + "".join(f"{cm[a][p]:>14,}" for p in atai.CLASSES))
    f1s = []
    for c in atai.CLASSES:
        tp = cm[c][c]
        fp = sum(cm[o][c] for o in atai.CLASSES if o != c)
        fn = sum(cm[c][o] for o in atai.CLASSES if o != c)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
        print(f"  {c:<14} precision {p:6.1%}  recall {r:6.1%}  F1 {f1s[-1]:.3f}")
    print(f"  macro-F1 {sum(f1s) / len(f1s):.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Score Machine State predictions against ACTC labels.")
    ap.add_argument("--input", choices=INPUTS, default="quick", help="which run to score (default: quick)")
    ap.add_argument("--knn", action="store_true", help="the KNN baseline run (default: head)")
    ap.add_argument("--tag", default="", help="the head saved by 3_fine_tune --tag NAME")
    ap.add_argument("--compare", action="store_true", help="score the head and KNN runs side by side")
    ap.add_argument("--job", help="score this job id instead of the saved one")
    ap.add_argument("--window", type=int, help="the job's window (default: the saved one)")
    ap.add_argument("--step", type=int, help="the job's step (default: the saved one)")
    args = ap.parse_args()

    run, suffix = args.input, f"_{args.tag}" if args.tag else ""
    head = "head" + suffix
    classifiers = [head, "knn"] if args.compare else ["knn" if args.knn else head]
    for c in classifiers:
        job_id = args.job or atai.read_state(f"{run}_{c}_job_id.txt")
        if not job_id:
            sys.exit(f"No saved {run} {c} job. Run 4_batch_job/create_machine_state_job.py"
                     f" --input {run}{' --knn' if c == 'knn' else ' --tag ' + args.tag if args.tag else ''} first.")
        step = args.step or int(atai.read_state(f"{run}_{c}_step.txt") or 1)
        window = args.window or (int(atai.read_state(f"finetune_window{suffix}.txt") or atai.WINDOW)
                                 if c == head else atai.WINDOW)
        report(f"{'Fine-tuned head' if c == head else 'KNN baseline'} ({run}, {job_id})",
               evaluate(job_id, run, step, window))


if __name__ == "__main__":
    main()
