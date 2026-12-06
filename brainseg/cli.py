"""brainseg command line.

  python -m brainseg reference --dataset ds006557 [--people ...] [--workers 5] [--redo]
  python -m brainseg figures --people sub-HYPE00 ... [--scan HFC]      (local review figures, outside the repo)
  python -m brainseg review --person P --scan HFC --status accepted|corrected --reviewer NAME [--corrected FILE]
  python -m brainseg reviews                                          (review log status)
  python -m brainseg check-manifest MANIFEST.json                     (training leak check)
  python -m brainseg prepare-nnunet --out DIR [--dataset-id 501] [--source neurite_oasis_3d_sample]
  python -m brainseg volumes LABELS.nii.gz                             (ventricle volumes in mL, JSON)
"""
import argparse
import json
import sys

from lfseg import LfsegError


def _ref_one(args):
    person, dataset, redo = args
    from .reference import transfer_person
    try:
        r = transfer_person(person, dataset, redo=redo)
        return {"person": person, "set": r["set"], "excluded": r.get("excluded"), "gate": r["gate"],
                "volume_3T_ml": {k: v["volume_ml_3T"]["total"] for k, v in r["scans"].items()},
                "majority_vote_change_pct": {k: v["majority_vote_change_pct"]["total"] for k, v in r["scans"].items()}}
    except Exception as e:      # report, don't kill the pool
        return {"person": person, "error": repr(e)}


def cmd_reference(a):
    from lfseg.splits import load_split
    sets = load_split(a.dataset)["sets"]
    people = a.people or [p for s in sets.values() for p in s if not isinstance(p, dict)]
    jobs = [(p, a.dataset, a.redo) for p in people]
    if a.workers > 1:
        from multiprocessing import get_context
        with get_context("spawn").Pool(a.workers) as pool:
            rows = list(pool.imap(_ref_one, jobs))
    else:
        rows = [_ref_one(j) for j in jobs]
    for r in rows:
        print(json.dumps(r))
    bad = [r["person"] for r in rows if "error" in r]
    if bad:
        print("errors:", ", ".join(bad), file=sys.stderr)
        return 1
    return 0


def cmd_figures(a):
    from .reference import overlay
    for p in a.people:
        print("wrote", overlay(p, a.dataset, a.scan, a.out))
    return 0


def cmd_review(a):
    from .review import record_review
    print(json.dumps(record_review(a.person, a.scan, a.status, a.reviewer, a.corrected, a.dataset, a.note)))
    return 0


def cmd_reviews(a):
    from .review import review_status
    st = review_status()
    print(json.dumps(st, indent=1))
    return 0 if st["enough"] else 1


def cmd_check_manifest(a):
    from .manifest import check_manifest
    m = check_manifest(json.loads(open(a.manifest).read()))
    print("ok:", json.dumps(m))
    return 0


def cmd_prepare_nnunet(a):
    from .nnunet import prepare_oasis
    print(json.dumps(prepare_oasis(a.out, a.dataset_id, a.source, a.limit), indent=1))
    return 0


def cmd_volumes(a):
    import nibabel as nib
    import numpy as np
    from .labels import volumes_ml
    img = nib.load(a.labels)
    print(json.dumps(volumes_ml(np.asarray(img.dataobj).astype(np.int64), img.affine)))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="brainseg", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("reference"); s.add_argument("--dataset", default="ds006557"); s.add_argument("--people", nargs="*")
    s.add_argument("--workers", type=int, default=5); s.add_argument("--redo", action="store_true")
    s.set_defaults(f=cmd_reference)
    s = sub.add_parser("figures"); s.add_argument("--people", nargs="+", required=True)
    s.add_argument("--dataset", default="ds006557"); s.add_argument("--scan", default="HFC", choices=["HFC", "HFE"])
    s.add_argument("--out"); s.set_defaults(f=cmd_figures)
    s = sub.add_parser("review"); s.add_argument("--person", required=True)
    s.add_argument("--scan", default="HFC", choices=["HFC", "HFE"]); s.add_argument("--dataset", default="ds006557")
    s.add_argument("--status", required=True, choices=["accepted", "corrected"])
    s.add_argument("--reviewer", required=True); s.add_argument("--corrected"); s.add_argument("--note", default="")
    s.set_defaults(f=cmd_review)
    s = sub.add_parser("reviews"); s.set_defaults(f=cmd_reviews)
    s = sub.add_parser("check-manifest"); s.add_argument("manifest"); s.set_defaults(f=cmd_check_manifest)
    s = sub.add_parser("prepare-nnunet"); s.add_argument("--out", required=True)
    s.add_argument("--dataset-id", type=int, default=501); s.add_argument("--source", default="neurite_oasis_3d_sample")
    s.add_argument("--limit", type=int); s.set_defaults(f=cmd_prepare_nnunet)
    s = sub.add_parser("volumes"); s.add_argument("labels"); s.set_defaults(f=cmd_volumes)
    a = ap.parse_args(argv)
    try:
        return a.f(a)
    except LfsegError as e:
        print("error:", e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
