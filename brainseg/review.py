"""Hand-check log for transferred reference labels (spec: "Hand-checked reference subset").

Each review records the person, the 64 mT scan, accepted or corrected, the reviewer (a team member) and the Dice
between the transferred and the corrected label (1.0 when accepted). No result may be reported until at least
5 scans are reviewed (`require_reviews`). The log holds IDs and numbers only: runs/label_review.csv.
"""
import csv
import datetime as dt
import json
from pathlib import Path

import numpy as np

from lfseg import REPO, LfsegError
from lfseg.config import load_paths

from . import labels as L
from .reference import out_dir

LOG = REPO / "runs" / "label_review.csv"
FIELDS = ["date", "dataset", "person", "scan", "status", "reviewer", "dice_total", "dice_per_class", "note"]
MIN_REVIEWS = 5


def _dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2 * (a & b).sum() / s)


def record_review(person, scan, status, reviewer, corrected=None, dataset="ds006557", note="", log=None, cfg=None):
    if status not in ("accepted", "corrected"):
        raise LfsegError("status must be 'accepted' or 'corrected'")
    if not str(reviewer or "").strip():
        raise LfsegError("a reviewer (team member) must be named")
    ref_json = out_dir(dataset, person, cfg or load_paths()) / "reference.json"
    if not ref_json.exists():
        raise LfsegError(f"no transferred label for {person}; run `brainseg reference` first")
    ref = json.loads(ref_json.read_text())
    if ref.get("excluded"):
        raise LfsegError(f"{person} was excluded by the registration gate; nothing to review")
    if status == "accepted":
        if corrected:
            raise LfsegError("an accepted label has no corrected file; use --status corrected")
        dice_total, per = 1.0, {L.CLASSES[c]: 1.0 for c in L.VENTRICLES}
    else:
        if not corrected:
            raise LfsegError("--corrected FILE is required when status is 'corrected'")
        import nibabel as nib
        t_img, c_img = nib.load(ref["scans"][scan]["label_file"]), nib.load(corrected)
        if t_img.shape != c_img.shape or not np.allclose(t_img.affine, c_img.affine, atol=1e-3):
            raise LfsegError("the corrected label must be on the transferred label's grid (same shape and affine)")
        t, c = (np.asarray(i.dataobj).astype(np.int64) for i in (t_img, c_img))
        L.check_classes(c, "corrected label")
        dice_total = _dice(t > 0, c > 0)
        per = {L.CLASSES[k]: round(_dice(t == k, c == k), 4) for k in L.VENTRICLES}
    row = {"date": dt.date.today().isoformat(), "dataset": dataset, "person": person, "scan": scan, "status": status,
           "reviewer": reviewer.strip(), "dice_total": round(dice_total, 4), "dice_per_class": json.dumps(per),
           "note": note}
    log = Path(log or LOG)
    new = not log.exists()
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    return row


def read_reviews(log=None):
    log = Path(log or LOG)
    if not log.exists():
        return []
    with open(log, newline="") as f:
        return list(csv.DictReader(f))


def review_status(log=None):
    rows = read_reviews(log)
    latest = {}
    for r in rows:                                   # a later review of the same scan replaces the earlier one
        latest[(r["dataset"], r["person"], r["scan"])] = r
    d = [float(r["dice_total"]) for r in latest.values()]
    return {"reviewed_scans": len(latest), "required": MIN_REVIEWS, "enough": len(latest) >= MIN_REVIEWS,
            "corrected": sum(r["status"] == "corrected" for r in latest.values()),
            "median_dice_transferred_vs_corrected": float(np.median(d)) if d else None}


def require_reviews(log=None):
    st = review_status(log)
    if not st["enough"]:
        raise LfsegError(f"only {st['reviewed_scans']} of {MIN_REVIEWS} reference labels are hand-checked; "
                         "no result may be reported yet (spec: Hand-checked reference subset)")
    return st
