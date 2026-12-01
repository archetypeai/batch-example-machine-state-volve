#!/usr/bin/env python3
"""
Fine-tune an Omega classification head on the reference wells (F-10, F-4).

    POST /fine-tuning/jobs        model "omega", method "head"
    GET  /fine-tuning/jobs/{id}   status, events, checkpoints

The head is a small network trained on frozen Omega embeddings of labelled windows;
the encoder's weights never change. Training files: data/head/volve_head_train_*.csv,
validation: data/head/volve_head_val_*.csv, one class per file.

The worker saves a checkpoint each time validation improves, so the highest step is
the best. Its id goes to data/checkpoint_id.txt for 4_batch_job.

Usage:
    python 3_fine_tune/create_fine_tune_job.py [--seed N] [--window N] [--tag NAME] [--background]
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import atai  # noqa: E402
from background import add_background_flag, maybe_detach  # noqa: E402

TERMINAL = {"SUCCEEDED", "COMPLETED", "FAILED", "CANCELLED", "CANCELED", "STOPPED"}


def files(split: str) -> list:
    return [{"type": "n_shot", "file_id": name, "label": cls, "format": "csv"}
            for name, cls in atai.head_files(split)]


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune an Omega head on the reference wells.")
    ap.add_argument("--seed", type=int, default=0, help="training seed (default 0); runs vary by seed")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--window", type=int, default=atai.WINDOW, help=f"rows per window (default {atai.WINDOW})")
    ap.add_argument("--tag", default="", help="save as checkpoint_id_<tag>.txt, to keep several heads")
    add_background_flag(ap, default_log="outputs/logs/fine_tune.log")
    args = ap.parse_args()
    maybe_detach(args)

    body = {
        "name": "volve-omega-head",
        "seed": args.seed,
        "model": "omega",
        "method": {"type": "head", "head": {
            "hyperparameters": {"batch_size": 32, "n_epochs": args.epochs},
            "reader": {"window_size": args.window, "step_size": 4, "data_columns": atai.CHANNELS},
        }},
        "training_files": files("train"),
        "validation_files": files("val"),
    }
    print(f"Fine-tuning an Omega head on {atai.BASE}")
    print(f"  window {args.window}, seed {args.seed}, epochs {args.epochs}, {len(body['training_files'])} training and "
          f"{len(body['validation_files'])} validation files")
    r = atai.post("/fine-tuning/jobs", body)
    if not r.ok:
        sys.exit(f"Job creation failed ({r.status_code}): {r.text}")
    job = r.json()
    print(f"  job {job['id']}, base model {job.get('base_model_tag') or '?'}")
    atai.write_state("fine_tune_job_id.txt", job["id"])

    job = atai.watch(f"/fine-tuning/jobs/{job['id']}", TERMINAL, interval=20)
    if job["status"] not in {"SUCCEEDED", "COMPLETED"}:
        sys.exit(f"Fine-tune ended {job['status']}: {json.dumps(job.get('error'))}")

    checkpoints = sorted(atai.list_all(f"/fine-tuning/jobs/{job['id']}/checkpoints"), key=lambda c: c.get("step", 0))
    if not checkpoints:
        sys.exit("The job produced no checkpoints.")
    print("\nCheckpoints:")
    for c in checkpoints:
        print(f"  {c['id']}  step {c.get('step')}  {json.dumps(c.get('metrics'))}")
    best = checkpoints[-1]
    suffix = f"_{args.tag}" if args.tag else ""
    atai.write_state(f"checkpoint_id{suffix}.txt", best["id"])
    atai.write_state(f"finetune_window{suffix}.txt", str(args.window))
    print(f"\nBest (highest step): {best['id']}, saved to data/checkpoint_id{suffix}.txt")
    print(f"Next: python 4_batch_job/create_machine_state_job.py{' --tag ' + args.tag if args.tag else ''}")


if __name__ == "__main__":
    main()
