"""Per-person, per-class metrics: Dice, HD95 (mm), volumes (mL) and volume error (spec: segmentation-evaluation).

Empty-structure rules: absent in both -> Dice NA (None), HD95 NA; absent in exactly one -> Dice 0, HD95 inf.
HD95 = max of the two directed 95th-percentile surface distances (MONAI's definition), in mm from voxel spacing.
"""
import math

import numpy as np
from scipy import ndimage

from .. import LfsegError

AFFINE_TOL = 1e-3


def check_grid(pred_shape, pred_affine, ref_shape, ref_affine, who=""):
    if tuple(pred_shape) != tuple(ref_shape) or not np.allclose(pred_affine, ref_affine, atol=AFFINE_TOL):
        raise LfsegError(f"prediction and reference grids differ{f' for {who}' if who else ''}: "
                         f"shape {tuple(pred_shape)} vs {tuple(ref_shape)} or affine differs by > {AFFINE_TOL} mm")


def dice(a, b):
    sa, sb = int(a.sum()), int(b.sum())
    if sa == 0 and sb == 0:
        return None
    return 2.0 * int(np.logical_and(a, b).sum()) / (sa + sb)


def _surface(m):
    return m & ~ndimage.binary_erosion(m, structure=ndimage.generate_binary_structure(m.ndim, 1), border_value=0)


def hd95(a, b, spacing):
    if not a.any() and not b.any():
        return None
    if not a.any() or not b.any():
        return math.inf
    sa, sb = _surface(a), _surface(b)
    dist_to_b = ndimage.distance_transform_edt(~sb, sampling=spacing)
    dist_to_a = ndimage.distance_transform_edt(~sa, sampling=spacing)
    return float(max(np.percentile(dist_to_b[sa], 95), np.percentile(dist_to_a[sb], 95)))


def evaluate_arrays(pred, ref, spacing, classes, groups=None):
    """classes: {name: label}; groups: {name: [labels]} (e.g. total ventricles). One dict per class/group."""
    voxel_ml = float(np.prod(spacing)) / 1000.0
    targets = {n: [v] for n, v in classes.items()}
    targets.update(groups or {})
    rows = []
    for name, labels in targets.items():
        a, b = np.isin(pred, labels), np.isin(ref, labels)
        vp, vr = a.sum() * voxel_ml, b.sum() * voxel_ml
        err = (vp - vr) / vr * 100 if vr > 0 else (None if vp == 0 else math.inf)
        rows.append({"class": name, "dice": dice(a, b), "hd95_mm": hd95(a, b, spacing),
                     "ref_ml": round(vr, 4), "pred_ml": round(vp, 4),
                     "vol_err_pct": None if err is None else (err if math.isinf(err) else round(err, 3)),
                     "abs_vol_err_pct": None if err is None else (abs(err) if math.isinf(err) else round(abs(err), 3)),
                     "miss": a.any() != b.any()})
    return rows


def evaluate_files(pred_path, ref_path, classes, groups=None, who=""):
    import nibabel as nib
    p, r = nib.load(str(pred_path)), nib.load(str(ref_path))
    check_grid(p.shape, p.affine, r.shape, r.affine, who or str(pred_path))
    pred = np.asarray(p.dataobj).astype(np.int32)
    ref = np.asarray(r.dataobj).astype(np.int32)
    return evaluate_arrays(pred, ref, r.header.get_zooms()[:3], classes, groups)
