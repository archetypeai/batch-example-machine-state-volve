"""Shared Archetype AI platform client for this example (Platform API 2.0).

Every path is relative to {root}/api: `/files/...`, `/fine-tuning/jobs/...`,
`/batch/jobs/...`. ATAI_API_ENDPOINT may be the bare root or end in /api; both
resolve to the same base.

Reads ATAI_API_KEY and ATAI_API_ENDPOINT from the environment, then from .env at the
repo root. A value exported in your shell wins over .env: `unset` it if requests
hit the wrong environment.
"""

from __future__ import annotations

import csv
import os
import re
import sys
import time
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parent
DATA_DIR = REPO / "data"
HEAD_DIR = DATA_DIR / "head"

# Window the head trains and classifies at: 64 rows, about 5 minutes of rig time.
WINDOW = 64
CHANNELS = ["BPOS", "DBTM", "FLWI", "HDTH", "HKLD", "ROP", "RPM", "SPPA", "WOB"]
TIMESTAMP = "DATE_TIME"
CLASSES = ("drilling", "not_drilling")
NSHOT_FILES = {"drilling": "volve_drilling.csv", "not_drilling": "volve_not_drilling.csv"}


def _load_dotenv() -> None:
    env = REPO / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            k, v = k.strip(), v.strip().strip('"').strip("'")
            shell = os.environ.get(k)
            if shell is not None and shell != v and k.startswith("ATAI_"):
                shown = shell if k == "ATAI_API_ENDPOINT" else shell[:6] + "…"
                print(f"[atai] {k} from your shell ({shown}) overrides .env. "
                      f"Run `unset {k}` to use .env.", file=sys.stderr)
            os.environ.setdefault(k, v)


_load_dotenv()


def api_base(endpoint: str) -> str:
    e = endpoint.strip().rstrip("/")
    e = re.sub(r"/v[0-9]+(\.[0-9]+)*$", "", e)
    e = re.sub(r"/api$", "", e)
    return e + "/api"


BASE = api_base(os.environ.get("ATAI_API_ENDPOINT", ""))
AUTH = {"Authorization": f"Bearer {os.environ.get('ATAI_API_KEY', '')}"}


def get(path: str, params: dict | None = None) -> dict:
    """GET {BASE}{path} as JSON. Retries 5xx and network drops (a laptop going offline)."""
    wait = 5
    while True:
        try:
            r = requests.get(f"{BASE}{path}", headers=AUTH, params=params, timeout=60)
            if r.status_code < 500:
                r.raise_for_status()
                return r.json()
            problem = f"{r.status_code} {r.reason}"
        except (requests.ConnectionError, requests.Timeout) as e:
            problem = str(e)
        print(f"  GET {path} failed ({problem}); retrying in {wait} s", file=sys.stderr, flush=True)
        time.sleep(wait)
        wait = min(wait * 2, 60)


def post(path: str, body: dict | None = None) -> requests.Response:
    """POST once (creates are not idempotent). Returns the response unchecked."""
    return requests.post(f"{BASE}{path}", headers={**AUTH, "Content-Type": "application/json"},
                         json=body, timeout=120)


def list_all(path: str, limit: int = 100) -> list:
    """Every item of a cursor-paginated list, oldest first.

    2.0 lists are {data, has_more, next_cursor}, newest first; the next (older) page
    is `after=<next_cursor>`.
    """
    items: list = []
    after = None
    while True:
        page = get(path, {"limit": limit, **({"after": after} if after else {})})
        items.extend(page.get("data") or [])
        after = page.get("next_cursor")
        if not page.get("has_more") or not after:
            return list(reversed(items))


def fetch_ref(ref: str) -> str:
    """Download a batch output. A ref is a root path (`/api/files/fil_…/content`) that
    needs auth; an absolute URL is presigned."""
    for attempt in range(6):
        try:
            if ref.startswith("/"):
                r = requests.get(f"{BASE}{re.sub(r'^/api(?=/)', '', ref)}", headers=AUTH, timeout=300)
            else:
                r = requests.get(ref, timeout=300)
            r.raise_for_status()
            return r.text
        except (requests.ConnectionError, requests.Timeout) as e:
            print(f"  download failed ({e}); retrying", file=sys.stderr, flush=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"could not download {ref}")


def watch(path: str, terminal: set, interval: int = 30) -> dict:
    """Poll a batch or fine-tuning job, print new events, return the final job."""
    last, seen = None, set()
    while True:
        job = get(path)
        if job.get("status") != last:
            last = job.get("status")
            print(f"[{time.strftime('%H:%M:%S')}] status {last}", flush=True)
        for e in reversed(get(f"{path}/events", {"limit": 50}).get("data") or []):
            key = e.get("id") or (e.get("created_at"), e.get("message"))
            if key not in seen:
                seen.add(key)
                print(f"  {e.get('level', '')} {e.get('event_type') or e.get('type', '')}: "
                      f"{e.get('message') or '-'}", flush=True)
        if last in terminal:
            return job
        time.sleep(interval)


def head_files(split: str) -> list:
    """(file name, class) of every head fine-tuning file for split 'train' or 'val'."""
    out = []
    for cls in CLASSES:
        out += [(p.name, cls) for p in sorted(HEAD_DIR.glob(f"volve_head_{split}_{cls}_F-*.csv"))]
    if not out:
        raise SystemExit(f"No {HEAD_DIR}/volve_head_{split}_*.csv. Run 1_prepare_data/generate_labels.py.")
    return out


def check_columns(path: Path) -> None:
    """Fail early if a CSV doesn't have the columns the jobs read."""
    with open(path) as f:
        header = next(csv.reader(f))
    if header != [TIMESTAMP] + CHANNELS:
        raise SystemExit(f"{path} has columns {header}, expected {[TIMESTAMP] + CHANNELS}")


def read_state(name: str) -> str | None:
    p = DATA_DIR / name
    return p.read_text().strip() if p.exists() else None


def write_state(name: str, value: str) -> None:
    (DATA_DIR / name).write_text(value + "\n")
