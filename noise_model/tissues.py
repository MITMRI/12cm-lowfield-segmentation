"""Tissue classes from SynthSeg / FreeSurfer labels: 0 background, 1 CSF, 2 grey matter, 3 white matter, 4 other
head tissue (inside the head, outside the brain)."""
import numpy as np

BG, CSF, GM, WM, OTHER = 0, 1, 2, 3, 4
NAMES = {CSF: "csf", GM: "gm", WM: "wm", OTHER: "other"}

FS_CSF = [4, 5, 14, 15, 24, 43, 44, 31, 63]
FS_WM = [2, 7, 16, 28, 41, 46, 60, 77, 85, 251, 252, 253, 254, 255]
FS_GM = [3, 8, 10, 11, 12, 13, 17, 18, 26, 42, 47, 49, 50, 51, 52, 53, 54, 58]


def from_freesurfer(labels, head_mask=None):
    t = np.zeros(labels.shape, np.uint8)
    t[np.isin(labels, FS_CSF)] = CSF
    t[np.isin(labels, FS_GM)] = GM
    t[np.isin(labels, FS_WM)] = WM
    if head_mask is not None:
        t[(t == BG) & head_mask] = OTHER
    return t


def one_hot(tissue, classes=(BG, CSF, GM, WM, OTHER)):
    return np.stack([(tissue == c).astype(np.float32) for c in classes])
