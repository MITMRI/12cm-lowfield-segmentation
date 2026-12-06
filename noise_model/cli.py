"""noise_model command line.

  python -m noise_model fit --dataset ds006557 [--people ...] [--out scanner_profiles/NAME.json] [--workers 6]
  python -m noise_model apply --profile NAME --image 3T.nii.gz --tissue tissue.nii.gz [--labels lab.nii.gz]
                              --out-image out.nii.gz [--out-labels outlab.nii.gz] [--seed 0] [--no-contrast ...]
  python -m noise_model check --dataset ds006557 [--profile NAME] [--out docs/noise_model_check.md]
  python -m noise_model figures --people sub-HYPE00 ...   (registration overlays, local only, outside the repo)
  python -m noise_model describe NAME
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from lfseg import REPO, LfsegError


def cmd_fit(a):
    from lfseg.splits import load_split
    from .fit import fit_ds006557
    if a.dataset != "ds006557":
        raise LfsegError("only ds006557 fitting is implemented so far (LUMC needs SynthSeg labels on its 3 T scans)")
    people = a.people or load_split(a.dataset)["sets"]["train_validate"]
    out = a.out or str(REPO / "scanner_profiles" / f"{a.name}.json")
    prof, measures = fit_ds006557(people, a.name, a.workers, a.redo, out, a.redo_registration)
    print(f"wrote {out}")
    for w in prof["provenance"]["warnings"]:
        print("warning:", w)
    for p, why in prof["provenance"]["excluded"].items():
        print("excluded:", p, why)
    return 0


def cmd_apply(a):
    import nibabel as nib
    from lfseg.config import inside_repo
    from .apply import Stages, generate
    from .profile import load_profile
    for o in (a.out_image, a.out_labels):
        if o and inside_repo(o):
            raise LfsegError(f"{o} is inside the repository; write generated images under data_root")
    img = nib.load(a.image)
    tissue = np.asarray(nib.load(a.tissue).dataobj).astype(np.uint8) if a.tissue else None
    labels = None
    lab_aff = None
    if a.labels:
        li = nib.load(a.labels); labels = np.asarray(li.dataobj).astype(np.int16); lab_aff = li.affine
    st = Stages(contrast=not a.no_contrast, blur=not a.no_blur, resample=not a.no_blur, noise=not a.no_noise)
    x, lab, aff, info = generate(np.asarray(img.dataobj, np.float32), img.affine, load_profile(a.profile),
                                 labels=labels, tissue=tissue, stages=st, seed=a.seed, label_affine=lab_aff)
    nib.save(nib.Nifti1Image(x, aff), a.out_image)
    if a.out_labels and lab is not None:
        nib.save(nib.Nifti1Image(lab, aff), a.out_labels)
    for w in info["warnings"]:
        print("warning:", w)
    print(f"wrote {a.out_image}")
    return 0


def cmd_check(a):
    from lfseg.splits import load_split
    from .check import markdown, run_check
    from .profile import load_profile
    people = a.people or load_split(a.dataset)["sets"]["train_validate"]
    table = run_check(people, a.dataset, a.folds, load_profile(a.profile) if a.profile else None)
    md = markdown(table)
    print(md)
    if a.out:
        Path(a.out).write_text(md)
    failed = [r["quantity"] for r in table if not r["pass"]]
    if failed:
        print("FAILED:", ", ".join(failed), file=sys.stderr)
        return 1
    return 0


def cmd_figures(a):
    from lfseg.config import data_root, dataset_path, load_paths
    from .figures import overlay_person
    from .fit import ds006557_files, guard_people
    guard_people("ds006557", a.people)
    cfg = load_paths()
    root, seg = dataset_path("ds006557", cfg), dataset_path("ds006557_synthseg", cfg)
    cache = data_root(cfg) / "noise_model" / "ds006557"
    out = Path(a.out) if a.out else cache / "figures"
    for p in a.people:
        print("wrote", overlay_person(p, ds006557_files(root, seg, p), cache / p, out))
    return 0


def cmd_describe(a):
    from .profile import load_profile
    print(json.dumps(load_profile(a.name), indent=1))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="noise_model", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("fit"); s.add_argument("--dataset", default="ds006557"); s.add_argument("--people", nargs="*")
    s.add_argument("--name", default="hyperfine_swoop_64mT_T2"); s.add_argument("--out")
    s.add_argument("--workers", type=int, default=6); s.add_argument("--redo", action="store_true")
    s.add_argument("--redo-registration", action="store_true")
    s.set_defaults(f=cmd_fit)
    s = sub.add_parser("apply"); s.add_argument("--profile", required=True); s.add_argument("--image", required=True)
    s.add_argument("--tissue"); s.add_argument("--labels"); s.add_argument("--out-image", required=True)
    s.add_argument("--out-labels"); s.add_argument("--seed", type=int, default=0)
    for k in ("contrast", "blur", "noise"):
        s.add_argument(f"--no-{k}", action="store_true")
    s.set_defaults(f=cmd_apply)
    s = sub.add_parser("check"); s.add_argument("--dataset", default="ds006557"); s.add_argument("--people", nargs="*")
    s.add_argument("--profile"); s.add_argument("--folds", type=int, default=5); s.add_argument("--out")
    s.set_defaults(f=cmd_check)
    s = sub.add_parser("figures"); s.add_argument("--people", nargs="+", required=True); s.add_argument("--out")
    s.set_defaults(f=cmd_figures)
    s = sub.add_parser("describe"); s.add_argument("name"); s.set_defaults(f=cmd_describe)
    a = ap.parse_args(argv)
    try:
        return a.f(a)
    except LfsegError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
