"""Frozen person-level splits (spec: data-management).

A split file lists people, not scans, so every scan of a person lands in the same set. Each file is frozen by its
SHA-256 in splits/HASHES; a changed file blocks training and evaluation until the hash is updated in a commit that
says why.
"""
import hashlib
import json
from pathlib import Path

from . import REPO, LfsegError

SPLITS = REPO / "splits"
HASHES = SPLITS / "HASHES"


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def recorded_hashes(hashes=HASHES):
    out = {}
    if Path(hashes).exists():
        for line in Path(hashes).read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                h, name = line.split()
                out[name] = h
    return out


def check_split(path, hashes=HASHES):
    """Problems with one split file (empty list = OK)."""
    path = Path(path)
    problems = []
    rec = recorded_hashes(hashes).get(path.name)
    if rec is None:
        problems.append(f"{path.name}: no hash recorded in {Path(hashes).name}")
    elif rec != file_hash(path):
        problems.append(f"{path.name}: contents changed since it was frozen (hash mismatch); update "
                        f"{Path(hashes).name} in a commit that says why")
    d = json.loads(path.read_text())
    if d.get("unit") != "person":
        problems.append(f"{path.name}: unit must be 'person'")
    seen = {}
    for set_name, people in d.get("sets", {}).items():
        for p in people:
            if p in seen and seen[p] != set_name:
                problems.append(f"{path.name}: person {p} is in both '{seen[p]}' and '{set_name}'")
            elif p in seen:
                problems.append(f"{path.name}: person {p} listed twice in '{set_name}'")
            seen[p] = set_name
    return problems


def check_all(splits_dir=SPLITS, hashes=HASHES):
    problems = []
    for f in sorted(Path(splits_dir).glob("*.json")):
        problems += check_split(f, hashes)
    return problems


def load_split(dataset, splits_dir=SPLITS, hashes=HASHES):
    """Load a split, refusing to run if any check fails."""
    path = Path(splits_dir) / f"{dataset}.json"
    if not path.exists():
        raise LfsegError(f"no split file for '{dataset}' ({path})")
    problems = check_split(path, hashes)
    if problems:
        raise LfsegError("split check failed:\n  " + "\n  ".join(problems))
    return json.loads(path.read_text())


def set_of(split, person):
    for name, people in split["sets"].items():
        if person in people:
            return name
    return None


def test_sets(split):
    return [n for n in split["sets"] if n.startswith("test")]


def assert_no_test_people(people, split):
    """Abort if any person (e.g. from a training manifest) belongs to a test set."""
    leaked = sorted(p for p in set(people) if (set_of(split, p) or "").startswith("test"))
    if leaked:
        raise LfsegError(f"test people in a training/validation manifest for {split['dataset']}: {', '.join(leaked)}")


def assert_people_in_set(people, split, set_name):
    wrong = sorted(p for p in set(people) if set_of(split, p) != set_name)
    if wrong:
        raise LfsegError(f"people not in set '{set_name}' of {split['dataset']}: {', '.join(wrong)}")


def person_from_path(path):
    """BIDS-style person ID from a file or folder name (sub-XXXX), else the first path part starting with sub-."""
    for part in reversed(Path(path).parts):
        name = part.split("_")[0]
        if name.startswith("sub-"):
            return name
    raise LfsegError(f"cannot find a sub-* person ID in {path}")
