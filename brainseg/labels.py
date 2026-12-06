"""Ventricle classes (spec: brain-ventricle-segmentation, "Ventricle classes and volumes").

0 background, 1 left lateral (incl. inferior lateral), 2 right lateral (incl. inferior lateral), 3 third, 4 fourth.
Choroid plexus is excluded (design decision 3).
"""
import numpy as np

from lfseg import LfsegError

CLASSES = {0: "background", 1: "left_lateral", 2: "right_lateral", 3: "third", 4: "fourth"}
VENTRICLES = (1, 2, 3, 4)

# FreeSurfer / SynthSeg numbering
FS_TO_CLASS = {4: 1, 5: 1, 43: 2, 44: 2, 14: 3, 15: 4}
# neurite-OASIS seg35 numbering (seg35_labels.txt)
SEG35_TO_CLASS = {3: 1, 4: 1, 22: 2, 23: 2, 11: 3, 12: 4}
# seg35 -> FreeSurfer, so the noise model's tissue map (noise_model.tissues.from_freesurfer) works on OASIS
SEG35_TO_FS = {1: 2, 2: 3, 3: 4, 4: 5, 5: 7, 6: 8, 7: 10, 8: 11, 9: 12, 10: 13, 11: 14, 12: 15, 13: 16, 14: 17,
               15: 18, 16: 26, 17: 28, 18: 30, 19: 31, 20: 41, 21: 42, 22: 43, 23: 44, 24: 46, 25: 47, 26: 49,
               27: 50, 28: 51, 29: 52, 30: 53, 31: 54, 32: 58, 33: 60, 34: 62, 35: 63}


def _remap(labels, table, who):
    lab = np.asarray(labels)
    if not np.issubdtype(lab.dtype, np.integer):
        if not np.allclose(lab, np.round(lab)):
            raise LfsegError(f"{who}: label map is not integer-valued")
        lab = np.round(lab).astype(np.int32)
    if lab.min() < 0:
        raise LfsegError(f"{who}: negative label values")
    lut = np.zeros(int(lab.max()) + 1, np.uint8)
    for k, v in table.items():
        if k < len(lut):
            lut[k] = v
    return lut[lab]


def from_freesurfer(labels):
    """FreeSurfer / SynthSeg label map -> the 5 ventricle classes (uint8)."""
    return _remap(labels, FS_TO_CLASS, "FreeSurfer labels")


def from_seg35(labels):
    """neurite-OASIS seg35 map -> the 5 ventricle classes (uint8)."""
    return _remap(labels, SEG35_TO_CLASS, "seg35 labels")


def seg35_to_freesurfer(labels):
    lab = np.asarray(labels).astype(np.int32)
    lut = np.zeros(max(int(lab.max()), 35) + 1, np.int32)
    for k, v in SEG35_TO_FS.items():
        lut[k] = v
    return lut[lab]


def check_classes(labels, who="output"):
    vals = np.unique(np.asarray(labels))
    bad = [int(v) for v in vals if int(v) not in CLASSES]
    if bad:
        raise LfsegError(f"{who}: label values {bad} are not ventricle classes {sorted(CLASSES)}")


def volumes_ml(labels, affine):
    """Volume in mL of each ventricle class and their total (spec: JSON summary)."""
    check_classes(labels, "volumes")
    vox_ml = float(abs(np.linalg.det(np.asarray(affine)[:3, :3]))) / 1000.0
    counts = np.bincount(np.asarray(labels).ravel().astype(np.int64), minlength=5)
    out = {CLASSES[c]: round(float(counts[c]) * vox_ml, 3) for c in VENTRICLES}
    out["total"] = round(sum(out[CLASSES[c]] for c in VENTRICLES), 3)
    return out


def fraction_volumes_ml(fractions, affine):
    """Volumes from per-class fractions (channel = class), e.g. a 1 mm label map resampled as fractions onto a coarse
    grid: unlike a majority vote, this keeps thin structures' volume."""
    vox_ml = float(abs(np.linalg.det(np.asarray(affine)[:3, :3]))) / 1000.0
    out = {CLASSES[c]: round(float(np.asarray(fractions[c]).sum()) * vox_ml, 3) for c in VENTRICLES}
    out["total"] = round(sum(out[CLASSES[c]] for c in VENTRICLES), 3)
    return out
