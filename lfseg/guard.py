"""Pre-commit / CI guard: no scans or images of people in the repo (spec: data-management)."""
import fnmatch
import os
import sys
from pathlib import Path

from . import REPO

BLOCKED_EXT = (".nii", ".nii.gz", ".dcm", ".mgz", ".npz", ".h5", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".gif")
MAX_BYTES = 5 * 1024 * 1024
ALLOWLIST = REPO / ".guard-allowlist"


def allowlist(path=ALLOWLIST):
    if not Path(path).exists():
        return []
    return [l.strip() for l in Path(path).read_text().splitlines() if l.strip() and not l.startswith("#")]


def blocked(files, allow=None, root=REPO):
    """(file, reason) for every file that may not be committed."""
    allow = allowlist() if allow is None else allow
    out = []
    for f in files:
        rel = os.path.relpath(Path(root, f), root) if not Path(f).is_absolute() else os.path.relpath(f, root)
        if any(fnmatch.fnmatch(rel, pat) for pat in allow):
            continue
        low = rel.lower()
        if low.endswith(BLOCKED_EXT) or (low.endswith(".gz") and low[:-3].endswith(BLOCKED_EXT)):
            out.append((rel, "medical image or image file (scans and figures of people stay out of the repo)"))
            continue
        p = Path(root, rel)
        if p.is_file() and p.stat().st_size > MAX_BYTES:
            out.append((rel, f"larger than {MAX_BYTES // 2**20} MB"))
    return out


def main(files):
    bad = blocked(files)
    for f, why in bad:
        print(f"BLOCKED {f}: {why}", file=sys.stderr)
    if bad:
        print("Diagrams without person data can be added to .guard-allowlist (reviewed in the PR).", file=sys.stderr)
    return 1 if bad else 0
