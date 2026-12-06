"""Dataset locations come only from config/paths.yaml, which is git-ignored (spec: data-management)."""
from pathlib import Path

import yaml

from . import REPO, LfsegError

CONFIG = REPO / "config" / "paths.yaml"
EXAMPLE = REPO / "config" / "paths.example.yaml"


def load_paths(path=None):
    path = Path(path) if path else CONFIG
    if not path.exists():
        raise LfsegError(f"{path} does not exist. Copy {EXAMPLE.relative_to(REPO)} to "
                         f"config/paths.yaml and fill in the paths on this machine (it is git-ignored).")
    cfg = yaml.safe_load(path.read_text()) or {}
    if "data_root" not in cfg or "datasets" not in cfg:
        raise LfsegError(f"{path} needs 'data_root' and 'datasets' keys (see {EXAMPLE.name}).")
    return cfg


def inside_repo(p):
    p = Path(p).expanduser().resolve()
    return p == REPO or REPO in p.parents


def data_root(cfg=None):
    root = Path((cfg or load_paths())["data_root"]).expanduser()
    if inside_repo(root):
        raise LfsegError(f"data_root {root} is inside the repository; outputs must live outside it.")
    return root


def output_path(rel, cfg=None):
    """A path for generated outputs (images, checkpoints, figures): always under data_root, never in the repo."""
    p = Path(rel)
    p = p if p.is_absolute() else data_root(cfg) / p
    if inside_repo(p):
        raise LfsegError(f"{p} is inside the repository; write outputs under data_root ({data_root(cfg)}).")
    return p


def dataset_path(key, cfg=None, registry=None):
    """Path of a registered dataset. Unregistered keys and keys missing from the config are errors."""
    from .registry import load_registry
    reg = registry if registry is not None else load_registry()
    if key not in reg:
        raise LfsegError(f"dataset '{key}' has no entry in data/registry.yaml; register it before use.")
    cfg = cfg or load_paths()
    if key not in cfg["datasets"]:
        raise LfsegError(f"dataset '{key}' is registered but has no path in config/paths.yaml.")
    return Path(cfg["datasets"][key]).expanduser()
