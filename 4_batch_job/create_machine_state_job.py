#!/usr/bin/env python3
"""
Classify Volve windows as drilling / not_drilling with a Machine State batch job.

    POST /batch/jobs   pipeline machine-state-classification

By default the job uses the fine-tuned head from data/checkpoint_id.txt, attached on
`worker.fine_tune_checkpoint`. With --knn it attaches no checkpoint, and the job
classifies with a k-nearest-neighbour vote over the two n-shot files instead (the
baseline). `worker.n_shots` is required either way; with a checkpoint it is ignored.

    python 4_batch_job/create_machine_state_job.py                      # head, quick test (1,000 rows of F-9)
    python 4_batch_job/create_machine_state_job.py --input validation   # head, validation well F-9 (~5 min)
    python 4_batch_job/create_machine_state_job.py --input test         # head, the 10 test wells (~2-3 h)
    python 4_batch_job/create_machine_state_job.py --knn [--input ...]  # KNN baseline instead of the head

The job id goes to data/<input>_<classifier>_job_id.txt (e.g. validation_head_job_id.txt)
for 5_evaluate.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import atai  # noqa: E402
from background import add_background_flag, maybe_detach  # noqa: E402

INPUTS = {"quick": "volve_quick_test.csv", "validation": "volve_validation.csv", "test": "volve_inference.csv"}
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "CANCELED"}


def main() -> None:
    ap = argparse.ArgumentParser(description="Run a Machine State batch job on Volve.")
    ap.add_argument("--input", choices=INPUTS, default="quick", help="what to classify (default: quick)")
    ap.add_argument("--knn", action="store_true", help="KNN over the n-shot files instead of the fine-tuned head")
    ap.add_argument("--checkpoint", help="ckp_... to use (default: data/checkpoint_id.txt)")
    ap.add_argument("--tag", default="", help="use the head saved by 3_fine_tune --tag NAME")
    ap.add_argument("--step", type=int, default=1, help="rows between window starts (default 1)")
    add_background_flag(ap, default_log="outputs/logs/machine_state.log")
    args = ap.parse_args()
    maybe_detach(args)

    run = args.input
    classifier = "knn" if args.knn else "head" + (f"_{args.tag}" if args.tag else "")
    inputs = {
        "worker.inference": [{"file_id": INPUTS[run]}],
        "worker.n_shots": [{"file_id": f, "metadata": {"class": c}} for c, f in atai.NSHOT_FILES.items()],
    }
    window = atai.WINDOW
    if not args.knn:
        suffix = f"_{args.tag}" if args.tag else ""
        checkpoint = args.checkpoint or atai.read_state(f"checkpoint_id{suffix}.txt")
        if not checkpoint:
            sys.exit("No checkpoint. Run 3_fine_tune/create_fine_tune_job.py first, or pass --checkpoint ckp_...")
        inputs["worker.fine_tune_checkpoint"] = [{"kind": "checkpoint", "checkpoint_id": checkpoint, "metadata": {}}]
        window = int(atai.read_state(f"finetune_window{suffix}.txt") or window)  # the head only knows its training window

    body = {
        "name": f"volve-machine-state-{run}-{classifier}",
        "pipeline_type": "batch",
        "pipeline_key": "machine-state-classification",
        "inputs": inputs,
        "parameters": {"worker": {"parallelism": 1, "config": {
            "model_type": "omega_1_5_base",
            "reader_config": {"window_size": window, "step_size": args.step,
                              "timestamp_column": atai.TIMESTAMP, "data_columns": atai.CHANNELS},
            "classifier_config": {"n_neighbors": 5, "metric": "euclidean", "weights": "uniform"},
            "batch_size": 32,
            "flush_every_n_iteration": 1000,
        }}},
    }
    print(f"Machine State job on {atai.BASE}")
    print(f"  input {INPUTS[run]}, classifier {classifier}"
          + ("" if args.knn else f" ({inputs['worker.fine_tune_checkpoint'][0]['checkpoint_id']})")
          + f", window {window}, step {args.step}")
    r = atai.post("/batch/jobs", body)
    if not r.ok:
        sys.exit(f"Job creation failed ({r.status_code}): {r.text}")
    job_id = r.json()["id"]
    state = f"{run}_{classifier}_job_id.txt"
    atai.write_state(state, job_id)
    atai.write_state(f"{run}_{classifier}_step.txt", str(args.step))
    print(f"  job {job_id} (saved to data/{state})")

    job = atai.watch(f"/batch/jobs/{job_id}", TERMINAL)
    if job["status"] != "COMPLETED" or job.get("error"):
        sys.exit(f"Job ended {job['status']}; error: {job.get('error')}")
    if not args.knn:
        events = atai.list_all(f"/batch/jobs/{job_id}/events")
        if not any("fine-tuned" in (e.get("message") or "").lower() for e in events):
            sys.exit("The job never logged 'Loading fine-tuned configuration': it ran without the head.")
        print("The job loaded the fine-tuned head.")
    print(f"Next: python 5_evaluate/evaluate_results.py --input {run}"
          f"{' --knn' if args.knn else ' --tag ' + args.tag if args.tag else ''}")


if __name__ == "__main__":
    main()
