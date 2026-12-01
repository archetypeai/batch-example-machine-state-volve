# Machine State with a fine-tuned Omega head: Volve drilling

Classify drilling rig sensor data as `drilling` or `not_drilling` on the Archetype AI platform. A classification head is fine-tuned on Omega embeddings of two wells, then used by a Machine State batch job to classify ten wells it has never seen. The data is real: the [Equinor Volve Data Village](https://www.equinor.com/energy/volve-data-sharing), 7.4M labelled rows from 13 wells in the North Sea (2007–2016).

```mermaid
flowchart LR
    A["WITSML XML<br/>26 well folders"] -->|volve_to_csv.py| B["volve_raw.csv<br/>13 wells, 7.5M rows"]
    B -->|"generate_labels.py<br/>label, split by well"| R["Reference wells<br/>F-10, F-4"]
    B --> V["Validation well<br/>F-9"]
    B --> T["Test wells<br/>the other 10"]
    R -->|"head training files<br/>z-score stats"| F["Fine-tuning job<br/>model omega, method head"]
    F --> K["checkpoint<br/>ckp_…"]
    K --> M["Machine State batch job<br/>worker.fine_tune_checkpoint"]
    V -->|choose the head| M
    T -->|scored once| M
    M --> E["evaluate_results.py<br/>accuracy, macro-F1"]
```

| Step | Script | What it does |
|---|---|---|
| 1. Prepare | `1_prepare_data/` | WITSML XML → CSV, label every row, split by well, z-score, write the files |
| 2. Upload | `2_upload/upload_files.py` | Multipart upload of the files the jobs read |
| 3. Fine-tune | `3_fine_tune/create_fine_tune_job.py` | Train an Omega head on the reference wells, save the best checkpoint |
| 4. Classify | `4_batch_job/create_machine_state_job.py` | Machine State job that uses the head |
| 5. Evaluate | `5_evaluate/evaluate_results.py` | Score the predictions against the ACTC ground truth |

**Quick start:** every data file is already in `data/` (Git LFS). After [Setup](#1-setup), go to [Step 2: Upload](#step-2-upload).

## 1. Setup

```bash
git clone https://github.com/archetypeai/batch-example-machine-state-volve.git
cd batch-example-machine-state-volve
git lfs pull

cp .env.example .env          # then set ATAI_API_KEY
python3 -m venv myenv
source myenv/bin/activate
pip install requests
```

`.env` holds `ATAI_API_KEY` and `ATAI_API_ENDPOINT` (`.env.example` points at production, `https://platform.u1.archetypeai.app`). A variable already exported in your shell takes precedence over `.env`, and the scripts warn when that happens.

The upload, fine-tune and batch job scripts take `--background [LOG]`: the script keeps running after you close the terminal, keeps a Mac awake, and writes to a log under `outputs/logs/`.

## 2. Dataset

The [Equinor Volve Data Village](https://www.equinor.com/energy/volve-data-sharing) is real-time drilling data from the Volve field, released by Equinor under a modified CC BY 4.0 license (free for commercial use, must not be resold, must attribute Equinor).

A rig spends much of its time not drilling: tripping pipe in and out, making connections, circulating mud, or shut in. Telling drilling from everything else is the starting point for measuring productive time, spotting unexpected state changes, and building automated drilling advisors.

| Column | Description | Unit |
|---|---|---|
| `DATE_TIME` | Timestamp (Unix epoch) | s |
| `BPOS` | Block position, height of the travelling block | m |
| `DBTM` | Bit depth | m |
| `FLWI` | Flow in, mud flow rate into the hole | L/min |
| `HDTH` | Hole depth | m |
| `HKLD` | Hookload, weight hanging from the hook | kkgf |
| `ROP` | Rate of penetration | m/h |
| `RPM` | Rotary speed of the drill string | rpm |
| `SPPA` | Standpipe pressure | kPa |
| `WOB` | Weight on bit | kkgf |

The label comes from the rig's own activity code, ACTC:

| ACTC | Meaning | Label |
|---|---|---|
| 1, 2 | Drilling, reaming | `drilling` |
| 3, 4, 8, 9 | Off bottom, in slips, trip in slips, shut in | `not_drilling` |
| -1, 0, 5, 19, 20, empty | Ambiguous or unknown | skipped (1.4% of rows) |

## 3. Steps

### Step 1: Prepare the data (optional)

The output of this step is already in `data/`. To rebuild it from Equinor's release, register on the [Volve data sharing](https://www.equinor.com/energy/volve-data-sharing) page (free), download **WITSML Realtime drilling data** and unzip it (~18 GB, 26 well folders). Then:

```bash
python 1_prepare_data/volve_to_csv.py --input "~/Downloads/WITSML Realtime drilling data"   # ~7 min
python 1_prepare_data/generate_labels.py                                                    # ~2 min, ~6 GB RAM
```

`volve_to_csv.py` writes `data/volve_raw.csv`: 7,506,868 rows from 13 wells, one row per well and second, only rows with all 9 channels, sorted by well then time. The release stores F-5 in two folders (one a partial copy of the other); the script merges them.

`generate_labels.py` labels every row and splits **by well**, so no well is both trained on and scored:

| Role | Wells | Drilling | Not drilling | Used for |
|---|---|---:|---:|---|
| Reference | F-10, F-4 | 770,725 | 1,385,564 | Head training and validation files, n-shot files, z-score statistics |
| Validation | F-9 | 26,665 | 132,517 | Choosing between heads (seeds, window, training data) |
| Test | F-1, F-12, F-14, F-15, F-15A, F-15B, F-15S, F-5, F-7, F-9 A | 1,021,072 | 4,068,181 | Scored once, at the end |

Every channel is z-scored with the reference wells' mean and std (`volve_zscore_stats.json`).

| File | Rows | Contents |
|---|---:|---|
| `head/volve_head_train_<class>_<well>_<n>.csv` | 40 × 1,000 | Head training data: 10K rows per class and reference well |
| `head/volve_head_val_<class>_<well>_<n>.csv` | 8 × 1,000 | The fine-tune's own validation data, from the same wells |
| `volve_drilling.csv`, `volve_not_drilling.csv` | 2,000 each | N-shot files: the job requires them even with a head (see Step 4), and the KNN baseline uses them |
| `volve_quick_test.csv` | 1,000 | A stretch of F-9 with at least 200 windows of each class |
| `volve_validation.csv` | 159,182 | The validation well F-9 |
| `volve_inference.csv` | 5,089,253 | The 10 test wells, sorted by well then time |
| `volve_raw_labeled.csv` | 7,404,724 | Every labelled row with `well_id` and `label`: the ground truth for Step 5 |

**Spread the head's training data over many runs.** Each class's rows are cut into pieces of up to 1,000 rows from runs of at least 500 rows, taken round-robin across runs. Heads trained on a few long runs learned those runs and scored macro-F1 0.69–0.83 on F-9; heads trained on pieces spread this way scored 0.90–0.92. See [Results](#4-results).

### Step 2: Upload

```bash
python 2_upload/upload_files.py           # head files, n-shots, quick test, validation (~20 MB)
python 2_upload/upload_files.py --full    # also volve_inference.csv, the test wells (0.5 GB)
```

A file's name becomes its file id. If a file of that name is already uploaded with the same size, it is skipped. If the size differs, the script stops: rerun with `--replace` to delete the old copy and upload again, otherwise jobs would read the old data.

### Step 3: Fine-tune the head

```bash
python 3_fine_tune/create_fine_tune_job.py --seed 2    # ~2 min
```

```json
POST /api/fine-tuning/jobs
{
  "model": "omega",
  "seed": 2,
  "method": {"type": "head", "head": {
    "hyperparameters": {"batch_size": 32, "n_epochs": 30},
    "reader": {"window_size": 64, "step_size": 4, "data_columns": ["BPOS", "DBTM", "..."]}
  }},
  "training_files":   [{"type": "n_shot", "file_id": "volve_head_train_drilling_F-10_0.csv", "label": "drilling", "format": "csv"}, "..."],
  "validation_files": [{"type": "n_shot", "file_id": "volve_head_val_drilling_F-10_0.csv",   "label": "drilling", "format": "csv"}, "..."]
}
```

The Omega encoder stays frozen; only a small head on top of its embeddings is trained. The job saves a checkpoint each time its validation score improves, so the highest step is the best. Its id goes to `data/checkpoint_id.txt`, which Step 4 uses.

Heads vary by seed, so train a few and keep the one that scores best on the validation well. Seed 2 was the best here. Checkpoints belong to your organization, so you fine-tune your own.

```bash
python 3_fine_tune/create_fine_tune_job.py --seed 1 --tag s1                    # saves data/checkpoint_id_s1.txt
python 4_batch_job/create_machine_state_job.py --input validation --tag s1
python 5_evaluate/evaluate_results.py --input validation --tag s1
```

### Step 4: Classify with the head

```bash
python 4_batch_job/create_machine_state_job.py                       # quick test, 1,000 rows of F-9
python 4_batch_job/create_machine_state_job.py --input validation    # validation well F-9 (~5 min)
python 4_batch_job/create_machine_state_job.py --input test          # the 10 test wells (~2 h)
```

The head is attached on `worker.fine_tune_checkpoint`:

```json
POST /api/batch/jobs
{
  "pipeline_type": "batch",
  "pipeline_key": "machine-state-classification",
  "inputs": {
    "worker.inference": [{"file_id": "volve_inference.csv"}],
    "worker.n_shots": [
      {"file_id": "volve_drilling.csv",     "metadata": {"class": "drilling"}},
      {"file_id": "volve_not_drilling.csv", "metadata": {"class": "not_drilling"}}
    ],
    "worker.fine_tune_checkpoint": [{"kind": "checkpoint", "checkpoint_id": "ckp_...", "metadata": {}}]
  },
  "parameters": {"worker": {"parallelism": 1, "config": {
    "model_type": "omega_1_5_base",
    "reader_config": {"window_size": 64, "step_size": 1, "timestamp_column": "DATE_TIME", "data_columns": ["BPOS", "..."]},
    "classifier_config": {"n_neighbors": 5, "metric": "euclidean", "weights": "uniform"},
    "batch_size": 32,
    "flush_every_n_iteration": 1000
  }}}
}
```

- `window_size` must match the window the head was trained on; the script reads it from `data/finetune_window.txt`.
- `worker.n_shots` is required even with a checkpoint; the head ignores it.
- A job whose checkpoint isn't loaded can still complete, and its output looks the same. The script checks the job's events for `Loading fine-tuned configuration` and stops if it's missing.
- The output is a CSV of `DATE_TIME,Prediction`, one row per window, where `DATE_TIME` is the window's first row. A long output repeats the header row about every 475K rows ([PLDEV-2973](https://linear.app/archetype-ai/issue/PLDEV-2973)); Step 5 skips those rows.

`--knn` runs the same job without the checkpoint, classifying by a k-nearest-neighbour vote over the n-shot files. Use it for comparison.

### Step 5: Evaluate

```bash
python 5_evaluate/evaluate_results.py --input validation
python 5_evaluate/evaluate_results.py --input test
python 5_evaluate/evaluate_results.py --input validation --compare    # head vs the KNN baseline
```

At step 1, window *k* covers input rows *k* to *k* + 63, so each prediction is matched to its rows by position (and its timestamp checked). A window is scored only if all its rows come from one well and carry one label. The script prints accuracy, the confusion matrix, per-class precision, recall and F1, and macro-F1 (the mean of the two F1s, which matters here because only ~20% of rows are drilling).

## 4. Results

Production, `omega_1_5_base`, window 64, step 1.

**Choosing the head (validation well F-9, 138,596 scored windows):**

| Head | Training data | Macro-F1 | Accuracy |
|---|---|---:|---:|
| Seeds 0, 1, 2 | A few long runs | 0.69 / 0.83 / 0.80 | 79.2% (seed 0) |
| Seeds 0, 1, 2 | **Pieces from many runs, 10K rows per class and well** | 0.90 / 0.90 / **0.92** | 94.7–95.9% |
| Seeds 0, 1, 2 | Pieces from many runs, 30K rows per class and well | 0.82 / 0.91 / 0.85 | 88.9–95.6% |

The seed-2 head with 10K rows per class and well is the one used below.

**Test wells (scored once):**

| Classifier | Scored windows | Accuracy | Drilling precision | Drilling recall | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Fine-tuned head (seed 2) | 4,595,500 | 87.3% | 60.1% | 89.0% | 0.818 |

The head finds 89% of drilling, but it also flags 490K not-drilling windows as drilling, so only 60% of its drilling calls are right. Most of those false alarms (460K) come from four wells with long not-drilling stretches: F-12, F-14, F-15S and F-5. Most missed drilling is in F-9 A (43% missed) and F-15B (31%).

**What we learned:**

- The head scores 0.99 on its own validation rows (from the reference wells), 0.92 on F-9 and 0.82 on the test wells. It partly learns well-specific patterns, so judge heads on wells they weren't trained on, and expect one validation well to overestimate the result.
- Spreading the training data over many runs helped most. More data, a longer window and fewer epochs didn't.
- Results vary a lot by seed: train a few and choose on the validation well.

## Data attribution

The drilling sensor data is from the **Equinor Volve Data Village**, released under a modified CC BY 4.0 license. It may be used for commercial and non-commercial purposes but may not be resold.

> Data provided by Equinor and the former Volve license partners (ExxonMobil Exploration & Production Norway AS and Bayerngas Norge AS). [Terms and Conditions](https://www.equinor.com/energy/volve-data-sharing).

## License

The code is licensed under [Apache 2.0](LICENSE). The Volve data keeps its own license; see [Data attribution](#data-attribution).
