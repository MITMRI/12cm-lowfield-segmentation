"""Run log and test-set lock (spec: segmentation-evaluation).

runs/log.jsonl: one line per evaluation tying numbers to code, config, data and outputs.
runs/test_locks.json: first evaluation of a test set locks it; later ones are refused until a person removes the
entry in a commit that says why.
"""
import datetime as dt
import json
import subprocess
import uuid
from pathlib import Path

from .. import REPO, LfsegError
from ..registry import registry_hash
from ..splits import recorded_hashes

RUNS = REPO / "runs"
LOG = RUNS / "log.jsonl"
LOCKS = RUNS / "test_locks.json"


def git_state():
    def run(*a):
        return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD") or None, "dirty": bool(run("status", "--porcelain", "--", "lfseg"))}


def lock_key(change, dataset, set_name):
    return f"{change}:{dataset}:{set_name}"


def load_locks(path=None):
    path = path or LOCKS
    return json.loads(Path(path).read_text()) if Path(path).exists() else {}


def check_lock(change, dataset, set_name, path=None):
    path = path or LOCKS
    entry = load_locks(path).get(lock_key(change, dataset, set_name))
    if entry:
        raise LfsegError("test set already evaluated once; refusing to evaluate again.\n"
                         f"  lock entry: {json.dumps(entry)}\n"
                         f"  to re-run, a person removes this entry from {Path(path).name} in a commit that says why")


def write_lock(change, dataset, set_name, entry, path=None):
    path = path or LOCKS
    locks = load_locks(path)
    locks[lock_key(change, dataset, set_name)] = entry
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(locks, indent=1, sort_keys=True) + "\n")


def new_run_id(setup):
    return f"{dt.datetime.now():%Y%m%d-%H%M%S}-{setup}-{uuid.uuid4().hex[:6]}"


def append_log(entry, path=None):
    path = path or LOG
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")


def base_entry(run_id, **kw):
    return {"run_id": run_id, "time": dt.datetime.now().isoformat(timespec="seconds"), "git": git_state(),
            "registry_sha": registry_hash(), "split_hashes": {k: v[:12] for k, v in recorded_hashes().items()}, **kw}
