"""Training leak check (spec: "Training uses only training-split people").

A training run's manifest lists, per dataset, the people whose scans or labels it uses (for training, validation,
noise fitting, normalization statistics or hyperparameter choice):

    {"run": "A2-seed1", "datasets": {"neurite_oasis_3d": ["OAS1_0001", ...], "ds006557": ["sub-HYPE00", ...]}}

Every dataset must be registered. If it has a frozen split, every person must be in it and none may be in a test
set; otherwise the run aborts. Datasets without a split (OASIS: training only, never tested on) pass on registration.
"""
from lfseg import LfsegError
from lfseg.registry import load_registry, require_registered
from lfseg.splits import SPLITS, assert_no_test_people, load_split, set_of


def check_manifest(manifest, reg=None, splits_dir=None):
    if "datasets" not in manifest or not isinstance(manifest["datasets"], dict) or not manifest["datasets"]:
        raise LfsegError("manifest has no 'datasets' mapping")
    reg = load_registry() if reg is None else reg
    sd = splits_dir or SPLITS
    summary = {}
    for ds, people in manifest["datasets"].items():
        require_registered(ds, reg)
        people = list(people)
        if (sd / f"{ds}.json").exists():
            split = load_split(ds, sd)
            assert_no_test_people(people, split)
            unknown = sorted(p for p in set(people) if set_of(split, p) is None)
            if unknown:
                raise LfsegError(f"people not in the frozen {ds} split: {', '.join(unknown)}")
            summary[ds] = {"people": len(set(people)), "split": "checked"}
        else:
            summary[ds] = {"people": len(set(people)), "split": "none (training-only dataset)"}
    return summary
