"""Generate a low-field-like image + labels from a 3 T image + labels (spec: Generate a low-field-like pair).

Order: contrast mapping -> PSF blur + slice profile -> resample to the profile grid -> complex noise with the
profile's spectrum and brightness-scaled SD -> magnitude. Images come out in units of the white-matter median when
contrast mapping is on, else in the input's units.
"""
from dataclasses import dataclass

import functools

import numpy as np
from scipy import ndimage

from lfseg import LfsegError
from . import grid, tissues
from .profile import TISSUES, value

TISSUE_IDS = (tissues.CSF, tissues.GM, tissues.WM, tissues.OTHER)


@dataclass
class Stages:
    contrast: bool = True
    blur: bool = True          # PSF + slice profile
    resample: bool = True      # to the profile's voxel grid (images and labels)
    noise: bool = True
    baseline: str | None = None     # None | "gaussian" | "histmatch"
    gaussian_sd: float = 0.0        # for baseline "gaussian", in image units
    reference: np.ndarray | None = None   # for baseline "histmatch"


@dataclass
class Jitter:
    """Multipliers on profile parameters (1 = as fitted)."""
    noise: float = 1.0
    blur: float = 1.0
    contrast: dict | None = None    # per tissue name


def check_inputs(image, affine, labels=None, tissue=None, label_affine=None):
    if not np.all(np.isfinite(image)):
        raise LfsegError("image has NaN or infinite values")
    if np.any(image < 0):
        raise LfsegError("image has negative values (expected a magnitude image)")
    for name, m in (("labels", labels), ("tissue map", tissue)):
        if m is None:
            continue
        if m.shape != image.shape:
            raise LfsegError(f"{name} shape {m.shape} differs from image shape {image.shape}")
        if not np.issubdtype(m.dtype, np.integer) and not np.all(np.mod(m, 1) == 0):
            raise LfsegError(f"{name} has non-integer values")
    if label_affine is not None and not np.allclose(label_affine, affine, atol=1e-3):
        raise LfsegError("label map affine differs from the image affine by more than 1e-3 mm")


def _median(x, mask, n=200_000, rng=None):
    v = x[mask]
    if v.size == 0:
        return None
    if v.size > n:
        v = (rng or np.random.default_rng(0)).choice(v, n, replace=False)
    return float(np.median(v))


def wm_median(image, tissue):
    m = _median(image, tissue == tissues.WM) if tissue is not None else None
    if m is None or m <= 0:
        m = float(np.percentile(image[image > 0], 75)) if np.any(image > 0) else 1.0
    return m


def contrast_map(image, tissue, profile, jitter=None):
    """Scale each tissue so its median / white-matter median matches the profile; returns WM-median units.

    A hard per-tissue scale: the PSF blur that follows softens tissue boundaries."""
    if profile["contrast"]["status"] != "fitted":
        raise LfsegError(f"profile {profile['profile']} has no fitted contrast; turn the contrast stage off")
    if tissue is None:
        raise LfsegError("contrast mapping needs a tissue map")
    rel = profile["contrast"]["relative_to_wm"]
    sub = (slice(None, None, 2),) * 3
    xs, ts = image[sub], tissue[sub]
    m_wm = wm_median(xs, ts)
    lut = np.ones(5, np.float32) / m_wm
    for t in TISSUE_IDS:
        name = tissues.NAMES[t]
        m_t = _median(xs, ts == t)
        target = value(rel.get(name)) if rel.get(name) is not None else None
        if m_t is not None and target is not None and m_t > 0:
            s = target / (m_t / m_wm)
            if jitter and jitter.contrast and name in jitter.contrast:
                s *= jitter.contrast[name]
            lut[t] = s / m_wm
    return image * lut[tissue]


def blur(image, affine, profile, jitter=1.0):
    vox, s_ax = grid.axis_voxel_mm(profile, affine)
    sp = grid.spacing(affine)
    sig_ip = value(profile["resolution"]["psf_sigma_in_plane_mm"]) * jitter
    sig_sl = value(profile["resolution"]["slice_fwhm_mm"]) / 2.3548 * jitter
    sig = np.array([sig_sl if ax == s_ax else sig_ip for ax in range(3)]) / sp
    # Only the bounding box of non-zero voxels (plus the kernel's reach) can change: blurring zeros gives zeros. Same
    # result as blurring everything, much cheaper for head scans that are mostly air.
    nz = [np.flatnonzero(np.any(image != 0, axis=tuple(a for a in range(3) if a != ax))) for ax in range(3)]
    if any(len(i) == 0 for i in nz):
        return image.copy()
    reach = [int(np.ceil(3.0 * s)) + 1 for s in sig]
    box = tuple(slice(max(0, i[0] - r), min(n, i[-1] + r + 1)) for i, r, n in zip(nz, reach, image.shape))
    if all(b.start == 0 and b.stop == n for b, n in zip(box, image.shape)):
        return ndimage.gaussian_filter(image, sigma=sig, mode="nearest", truncate=3.0)
    out = np.zeros_like(image)
    out[box] = ndimage.gaussian_filter(image[box], sigma=sig, mode="constant", cval=0.0, truncate=3.0)
    return out


def unit_shaped_noise(shape, kernel_px, rng, family="gaussian", nu=None):
    """Gaussian noise smoothed by a Gaussian kernel (px per axis), with unit robust SD (1.4826 x MAD = 1).

    Student-t: the smoothed unit Gaussian field is mapped through the t_nu quantile function (a Gaussian copula, via a
    lookup table), which keeps the neighbour correlation and gives t_nu marginals. It is then scaled so that the
    difference of two independent draws has robust SD sqrt(2): the fit measures both the SD and nu on rescan
    differences, so this is the scale that reproduces what was measured.
    """
    n = rng.standard_normal(shape, dtype=np.float32)
    k = np.asarray(kernel_px, float)
    if np.any(k > 0.05):
        n = ndimage.gaussian_filter(n, sigma=k, mode="wrap", truncate=3.0)
        imp = np.zeros([int(2 * np.ceil(3 * s) + 1) if s > 0.05 else 1 for s in k], np.float32)
        imp[tuple(d // 2 for d in imp.shape)] = 1
        kern = ndimage.gaussian_filter(imp, sigma=k, mode="constant", truncate=3.0)
        n /= np.float32(np.sqrt((kern ** 2).sum()))
    if family == "student_t":
        zs, ts, scale = _t_copula(round(float(nu), 3))
        n = np.interp(n, zs, ts).astype(np.float32) / np.float32(scale)
    return n


@functools.lru_cache(maxsize=8)
def _t_copula(nu):
    """Lookup table z -> t_nu quantile, and the robust SD of (X1 - X2) / sqrt(2) for X ~ t_nu."""
    from scipy import stats
    zs = np.linspace(-8, 8, 4001)
    ts = stats.t.ppf(stats.norm.cdf(zs), nu)
    x = stats.t.rvs(nu, size=(2, 400_000), random_state=np.random.default_rng(12345))
    d = (x[0] - x[1]) / np.sqrt(2)
    return zs, ts, float(1.4826 * np.median(np.abs(d - np.median(d))))


def noise_sd_map(b, fractions, profile, wm_unit, jitter=1.0):
    """SD per voxel: tissue fraction x local brightness inside tissues, background SD outside."""
    fr = profile["noise"]["fraction_of_brightness"]
    sd = fractions[0] * value(profile["noise"]["background_sd"]) * wm_unit
    for i, t in enumerate(TISSUE_IDS, start=1):
        sd = sd + fractions[i] * value(fr[tissues.NAMES[t]]) * b
    return sd * jitter


def add_noise(b, fractions, affine, profile, rng, wm_unit=1.0, jitter=1.0):
    k = profile["noise"]["kernel_sigma_px"]
    s_ax = grid.slice_axis(affine, profile.get("slice_orientation", "axial"))
    ip = [value(k["in_plane_0"]), value(k["in_plane_1"])]
    kern = [value(k["slice"]) if ax == s_ax else ip.pop(0) for ax in range(3)]
    dist = profile["noise"]["distribution"]
    fam, nu = dist["family"], (value(dist.get("nu")) if dist.get("nu") is not None else None)
    sd = noise_sd_map(b, fractions, profile, wm_unit, jitter)
    re = unit_shaped_noise(b.shape, kern, rng, fam, nu)
    im = unit_shaped_noise(b.shape, kern, rng, fam, nu)
    return np.sqrt((b + sd * re) ** 2 + (sd * im) ** 2)


def histmatch(image, reference, mask=None):
    src = image[mask] if mask is not None else image.ravel()
    q = np.linspace(0, 100, 1001)
    sq, rq = np.percentile(src, q), np.percentile(reference[reference > 0] if np.any(reference > 0) else reference, q)
    return np.interp(image, sq, rq)


def generate(image, affine, profile=None, labels=None, tissue=None, stages=None, seed=0, target_grid=None,
             jitter=None, label_affine=None):
    """Returns (image_out, labels_out, affine_out, info). `tissue` uses noise_model.tissues ids."""
    stages = stages or Stages()
    jitter = jitter or Jitter()
    image = np.asarray(image, np.float32)
    check_inputs(image, affine, labels, tissue, label_affine)
    rng = np.random.default_rng(seed)
    info = {"warnings": []}

    if stages.baseline == "gaussian":
        out = np.clip(image + rng.standard_normal(image.shape, dtype=np.float32) * np.float32(stages.gaussian_sd), 0,
                      None)
        return out, labels, affine, info
    if stages.baseline == "histmatch":
        if stages.reference is None:
            raise LfsegError("histmatch baseline needs a reference image")
        return histmatch(image, stages.reference, image > 0).astype(np.float32), labels, affine, info

    x = np.asarray(image, np.float32)
    wm_unit = 1.0
    if stages.contrast:
        x = contrast_map(x, tissue, profile, jitter)
    else:
        wm_unit = wm_median(image, tissue)
    if stages.blur:
        x = blur(x, affine, profile, jitter.blur)

    out_affine, out_shape = affine, x.shape
    if stages.resample:
        if target_grid is not None:
            out_shape, out_affine = tuple(target_grid[0]), target_grid[1]
        else:
            vox, _ = grid.axis_voxel_mm(profile, affine)
            out_shape, out_affine = grid.output_grid(x.shape, affine, vox)
        x = grid.resample(x, affine, out_shape, out_affine, order=1)
    x = np.clip(x, 0, None)

    lab_out = None
    lab_samples = tis_samples = None
    if stages.resample and (labels is not None or (stages.noise and tissue is not None)):
        pair = tuple(a for a in (labels, tissue if stages.noise else None) if a is not None)
        smp = grid.footprint_samples(tuple(np.asarray(a) for a in pair), affine, out_shape, out_affine)
        if labels is not None:
            lab_samples = smp[0]
        if stages.noise and tissue is not None:
            tis_samples = smp[-1]
    if labels is not None:
        if stages.resample:
            labels_arr = np.asarray(labels)
            ints = np.issubdtype(labels_arr.dtype, np.integer) and labels_arr.min() >= 0 and labels_arr.max() < 1 << 16
            cnt_in = np.bincount(labels_arr.ravel()) if ints else None
            values = (np.flatnonzero(cnt_in).astype(labels_arr.dtype) if ints else grid.label_values(labels_arr))
            lab_out = grid.resample_labels(labels_arr, affine, out_shape, out_affine, values, lab_samples)
            v_in = grid.spacing(affine).prod()
            v_out = grid.spacing(out_affine).prod()
            cnt_out = np.bincount(lab_out.ravel().astype(np.int64), minlength=len(cnt_in)) if ints else None
            for v in values:
                if v == 0:
                    continue
                a = (cnt_in[v] if ints else (labels_arr == v).sum()) * v_in
                b = (cnt_out[v] if ints else (lab_out == v).sum()) * v_out
                change = (b - a) / a * 100
                info.setdefault("label_volume_change_pct", {})[int(v)] = round(float(change), 2)
                if abs(change) >= 10:
                    info["warnings"].append(f"label {int(v)} volume changed by {change:.1f} % on resampling")
        else:
            lab_out = np.asarray(labels).copy()

    if stages.noise:
        if tissue is not None:
            fr = (grid.fractions_from_samples(tis_samples, [0, 1, 2, 3, 4])
                  if stages.resample else tissues.one_hot(tissue))
        else:   # no tissue map: one global fraction (median of the tissue fractions) inside the object
            fr = np.zeros((5,) + tuple(out_shape), np.float32)
            obj = x > 0.05 * (np.percentile(x[x > 0], 99) if np.any(x > 0) else 1)
            fr[0], fr[3] = ~obj, obj
        x = add_noise(x, fr, out_affine, profile, rng, wm_unit, jitter.noise)
    return x.astype(np.float32), lab_out, out_affine, info
