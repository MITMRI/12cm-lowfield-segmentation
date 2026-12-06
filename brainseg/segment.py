"""Segment a 64 mT scan (spec: "Accepted input", "Ventricle classes and volumes").

`segment()` takes a NIfTI in any orientation, checks its contrast against the model's, reorients it to RAS for the
predictor, maps the prediction back to the input's exact grid, checks the label values and writes a volume JSON.
The predictor is any callable (array in RAS, affine) -> label array of the same shape; `nnunet_predictor()` builds
one from a trained nnU-Net v2 model folder.
"""
import json
import re
from pathlib import Path

import numpy as np

from lfseg import LfsegError
from lfseg.config import inside_repo
from lfseg.sidecar import read_sidecar

from . import labels as L

CONTRAST_TOKENS = {"T2": re.compile(r"(?<![a-z])t2(?!\*)", re.I), "T1": re.compile(r"(?<![a-z])t1|mprage", re.I),
                   "FLAIR": re.compile(r"flair", re.I)}


def detect_contrast(image_path, sidecar=None):
    """Contrast from the BIDS suffix (_T2w / _T1w / _FLAIR) or the sidecar's series/protocol/sequence names.
    FLAIR is checked first, as FLAIR series are often also named T2."""
    texts = [Path(image_path).name.replace(".nii.gz", "").replace(".nii", "")]
    sc = Path(sidecar) if sidecar else Path(str(image_path).replace(".nii.gz", ".json").replace(".nii", ".json"))
    if sc.exists():
        d = read_sidecar(sc)
        texts += [str(d.get(k, "")) for k in ("SeriesDescription", "ProtocolName", "SequenceName", "PulseSequenceName")]
    for name in ("FLAIR", "T2", "T1"):
        if any(CONTRAST_TOKENS[name].search(t) for t in texts if t):
            return name
    return None


def check_contrast(image_path, expected="T2", sidecar=None, allow_unknown=False):
    found = detect_contrast(image_path, sidecar)
    if found is None and not allow_unknown:
        raise LfsegError(f"cannot tell the contrast of {Path(image_path).name}; the model expects {expected} "
                         "(name the file *_{expected}w.nii.gz or give its sidecar)")
    if found is not None and found != expected:
        raise LfsegError(f"{Path(image_path).name} looks like {found}; the model expects {expected}")
    return found


def to_ras(img):
    import nibabel as nib
    ornt = nib.orientations.io_orientation(img.affine)
    ras = nib.as_closest_canonical(img)
    return ras, ornt


def from_ras(lab_ras, ornt):
    import nibabel as nib
    back = nib.orientations.ornt_transform(nib.orientations.axcodes2ornt("RAS"), ornt)
    return nib.orientations.apply_orientation(lab_ras, back)


def segment(image_path, predictor, out_labels, out_json=None, expected_contrast="T2", sidecar=None,
            allow_unknown_contrast=False):
    import nibabel as nib
    for p in (out_labels, out_json):
        if p and inside_repo(p):
            raise LfsegError(f"{p} is inside the repository; write outputs under data_root")
    check_contrast(image_path, expected_contrast, sidecar, allow_unknown_contrast)
    img = nib.load(str(image_path))
    if img.ndim != 3:
        raise LfsegError(f"expected a 3-D scan, got shape {img.shape}")
    ras, ornt = to_ras(img)
    x = np.asarray(ras.dataobj, np.float32)
    if not np.isfinite(x).all():
        raise LfsegError("scan contains NaN or infinite values")
    lab_ras = np.asarray(predictor(x, ras.affine))
    if lab_ras.shape != x.shape:
        raise LfsegError(f"predictor returned shape {lab_ras.shape}, expected {x.shape}")
    lab = from_ras(lab_ras, ornt).astype(np.uint8)
    L.check_classes(lab, "prediction")
    if lab.shape != img.shape:
        raise LfsegError("internal error: output shape differs from the input's")
    nib.save(nib.Nifti1Image(lab, img.affine, img.header), str(out_labels))
    summary = {"image": Path(image_path).name, "labels": {str(k): v for k, v in L.CLASSES.items()},
               "volume_ml": L.volumes_ml(lab, img.affine), "contrast": expected_contrast}
    if out_json:
        Path(out_json).write_text(json.dumps(summary, indent=1))
    return lab, summary


def nnunet_predictor(model_dir, folds=(0, 1, 2, 3, 4), device="cuda", checkpoint="checkpoint_final.pth"):
    """Predictor from a trained nnU-Net v2 model folder (needs nnunetv2 and torch; not installed locally yet)."""
    try:
        import torch
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    except ImportError as e:
        raise LfsegError("nnunetv2 / torch are not installed in this environment") from e
    pred = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True, device=torch.device(device))
    pred.initialize_from_trained_model_folder(str(model_dir), use_folds=tuple(folds), checkpoint_name=checkpoint)

    def run(x, affine):
        arr, props = to_nnunet(x, affine)
        return from_nnunet(pred.predict_single_npy_array(arr, props, None, None, False))
    return run


def to_nnunet(x, affine):
    """Array and properties exactly as nnU-Net's NibabelIO.read_images builds them from a file with this array and
    affine (the model was trained through NibabelIO): axes transposed (2, 1, 0), spacing reversed, channel first."""
    spacing = [float(v) for v in np.sqrt((np.asarray(affine)[:3, :3] ** 2).sum(0))]
    return np.asarray(x, np.float32).transpose((2, 1, 0))[None], {"spacing": spacing[::-1]}


def from_nnunet(seg):
    """Undo to_nnunet's transpose on a predicted label array (as NibabelIO.write_seg does)."""
    return np.asarray(seg).transpose((2, 1, 0))
