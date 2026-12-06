"""Training-time augmentation (spec: Training-time augmentation).

Resampling changes array shapes, which a patch-based trainer (nnU-Net) can't do on the fly, so the work is split:

1. `prepare` (offline, once per training scan): contrast mapping, the PSF at the low end of its jitter range, and
   resampling of image, labels and tissue fractions to the profile grid. No noise.
2. `augment` (every time a sample is drawn): per-tissue contrast jitter, the rest of the blur (so the total PSF is
   anywhere in its jitter range), and a fresh noise draw with jittered level.

Default ranges: noise x[0.8, 1.2], blur x[0.75, 1.25], contrast x[0.9, 1.1] per tissue; probability 1.0.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from . import grid, tissues
from .apply import Jitter, Stages, add_noise, generate
from .profile import value


@dataclass
class Ranges:
    noise: tuple = (0.8, 1.2)
    blur: tuple = (0.75, 1.25)
    contrast: tuple = (0.9, 1.1)
    probability: float = 1.0


@dataclass
class Prepared:
    image: np.ndarray
    labels: np.ndarray | None
    fractions: np.ndarray            # (5, ...) background, csf, gm, wm, other on the profile grid
    affine: np.ndarray
    blur_low: float = 0.75
    info: dict = field(default_factory=dict)


def prepare(image, affine, labels, tissue, profile, ranges=None, contrast=True):
    ranges = ranges or Ranges()
    st = Stages(contrast=contrast, blur=True, resample=True, noise=False)
    x, lab, aff, info = generate(image, affine, profile, labels=labels, tissue=tissue, stages=st,
                                 jitter=Jitter(blur=ranges.blur[0]))
    fr = grid.resample_fractions_int(tissue, [0, 1, 2, 3, 4], affine, x.shape, aff)
    return Prepared(x, lab, fr, aff, ranges.blur[0], info)


def draw_jitter(rng, ranges=None):
    r = ranges or Ranges()
    return {"noise": float(rng.uniform(*r.noise)), "blur": float(rng.uniform(*r.blur)),
            "contrast": {t: float(rng.uniform(*r.contrast)) for t in ("csf", "gm", "wm", "other")}}


def augment(p: Prepared, profile, rng, ranges=None):
    """One augmented image (labels unchanged). rng: numpy Generator (fresh draw each call)."""
    ranges = ranges or Ranges()
    if rng.uniform() >= ranges.probability:
        return p.image.copy(), None
    j = draw_jitter(rng, ranges)
    x = p.image
    scale = p.fractions[0].copy()
    for i, name in enumerate(("csf", "gm", "wm", "other"), start=1):
        scale += p.fractions[i] * j["contrast"][name]
    x = x * scale
    extra = j["blur"] ** 2 - p.blur_low ** 2
    if extra > 0:
        vox, s_ax = grid.axis_voxel_mm(profile, p.affine)
        sp = grid.spacing(p.affine)
        ip = value(profile["resolution"]["psf_sigma_in_plane_mm"]) * np.sqrt(extra)
        sl = value(profile["resolution"]["slice_fwhm_mm"]) / 2.3548 * np.sqrt(extra)
        sig = np.array([sl if ax == s_ax else ip for ax in range(3)]) / sp
        x = ndimage.gaussian_filter(x, sig, mode="nearest", truncate=3.0)
    x = add_noise(np.clip(x, 0, None), p.fractions, p.affine, profile, rng, 1.0, j["noise"])
    return x.astype(np.float32), j


class NnUNetLowFieldNoise:
    """batchgeneratorsv2-style transform for nnU-Net v2 (image already prepared on the profile grid).

    nnU-Net patches carry no tissue map, so noise SD uses one global fraction (the profile's white-matter value) x
    local brightness, and contrast jitter is skipped; blur and noise jitter as in `augment`.
    """

    def __init__(self, profile, spacing_mm, ranges=None, seed=None):
        self.profile, self.ranges = profile, ranges or Ranges()
        self.affine = np.diag([*spacing_mm, 1.0])
        self.rng = np.random.default_rng(seed)

    def __call__(self, **data_dict):
        import torch
        img = data_dict["image"]
        out = []
        for c in range(img.shape[0]):
            x = img[c].numpy().astype(np.float32)
            lo = float(x.min())
            x = x - lo
            fr = np.zeros((5,) + x.shape, np.float32)
            fr[3] = 1
            p = Prepared(x, None, fr, self.affine, self.ranges.blur[0])
            y, _ = augment(p, self.profile, self.rng, self.ranges)
            out.append(torch.from_numpy(y + lo))
        data_dict["image"] = torch.stack(out)
        return data_dict
