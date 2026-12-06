"""Dataset registry: where each dataset came from, on what terms, and what is in it (spec: data-management)."""
import hashlib

import yaml

from . import REPO, LfsegError

REGISTRY = REPO / "data" / "registry.yaml"
STATUSES = {"have", "requested", "todo", "unavailable"}
REQUIRED = ["name", "source", "licence", "access_status", "approved_by", "date_obtained", "people", "scans",
            "field_T", "scanner", "sequences", "voxel_mm", "labels", "label_provenance"]


def load_registry(path=None):
    data = yaml.safe_load((path or REGISTRY).read_text()) or {}
    return data.get("datasets", {})


def registry_hash(path=None):
    return hashlib.sha256((path or REGISTRY).read_bytes()).hexdigest()[:12]


def _empty(v):
    return v is None or (isinstance(v, str) and v.strip() in ("", "TODO")) or (isinstance(v, (list, dict)) and not v)


def check_registry(reg=None):
    """Problems as a list of strings; empty means the registry passes."""
    reg = load_registry() if reg is None else reg
    problems = []
    for key, e in reg.items():
        status = e.get("access_status")
        if status not in STATUSES:
            problems.append(f"{key}: access_status '{status}' not one of {sorted(STATUSES)}")
            continue
        if status != "have":
            for f in ("name", "source"):
                if _empty(e.get(f)):
                    problems.append(f"{key}: '{f}' is empty")
            continue
        missing = [f for f in REQUIRED if _empty(e.get(f))]
        if missing:
            problems.append(f"{key}: status 'have' but empty: {', '.join(missing)}")
        if "approved_by" not in missing and _empty(e.get("approved_by")):
            problems.append(f"{key}: status 'have' needs approved_by")
    return problems


def require_registered(key, reg=None):
    reg = load_registry() if reg is None else reg
    if key not in reg:
        raise LfsegError(f"dataset '{key}' has no entry in data/registry.yaml")
    return reg[key]
