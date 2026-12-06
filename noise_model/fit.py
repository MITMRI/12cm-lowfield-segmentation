"""Fit a scanner profile (spec: Scanner profile fitting ... Parameter uncertainty).

Per person (cached under data_root/noise_model/<dataset>/<person>/, numbers only):
  1. Register the rescan E -> C (rigid) and 3 T -> C and 3 T -> E (rigid, then affine if it improves head overlap).
     Gate: the two routes 3 T -> C and 3 T -> E -> C agree within 2 mm RMS over brain voxels, >= 98 % of the brain
     lies inside C's head mask, and E -> C head-mask Dice >= 0.9. (Head-mask Dice 3 T vs 64 mT is reported but not
     gated on: scalp and fat look different at 64 mT and the coil's coverage differs, so it is 0.80-0.94 even when
     the brain is well aligned.)
  2. Tissue fractions on C's grid from SynthSeg labels on the 3 T scan; "pure" voxels: fraction >= 0.75, inside the
     head mask eroded by 2 voxels in-plane.
  3. Noise: d = C/median_WM(C) - E'/median_WM(E') (E' = E resampled onto C). Resampling smooths E's noise, so a
     matched simulation (unit noise with a Gaussian kernel, the same resampling) calibrates both the kernel (by
     matching d's neighbour correlations along each axis) and the SD factor. Per tissue: robust SD of d / local
     brightness (mean of the two scans), voxel by voxel.
     Background: same, outside the dilated head, corrected for Rayleigh statistics.
  4. Distribution: standardized d samples, kept for the person-level held-out likelihood test.
  5. Contrast: tissue median / WM median at low field (measured, i.e. after blurring); and the ratio to 3 T.
  6. Resolution: 3 T resampled to a fine grid aligned with C (C voxels / [2, 2, 5]), contrast-mapped, blurred with
     candidate PSFs, sampled at C's voxel centres; the PSF minimizing the squared difference to C (after a
     least-squares gain and offset) inside the brain, against plain box averaging over C's voxel (nominal).
  7. Pre-blur contrast: the values that, applied before the fitted PSF, give back the measured medians (thin CSF
     loses brightness to partial volume, so it needs a higher value); the PSF is refitted once with them.
Aggregate: median over people with a bootstrap 95 % CI; warn when a CI is wider than +-25 % of the value.
"""
import datetime as dt
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from scipy import ndimage, stats

from lfseg import REPO, LfsegError
from lfseg.config import dataset_path, data_root, load_paths
from lfseg.evaluation.stats import bootstrap_ci
from lfseg.splits import SPLITS, file_hash, load_split, set_of
from . import grid, io, tissues
from .apply import unit_shaped_noise

PURE = 0.75
GATE_RMS_MM = 2.0          # 3 T -> C vs 3 T -> E -> C, RMS over brain voxels
GATE_BRAIN_IN_HEAD = 0.98
RAYLEIGH_SD = math.sqrt(2 - math.pi / 2)
PSF_SIG_MM = [0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.2, 2.6, 3.0]
SLICE_FWHM_MM = [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 14.0]
KERNEL_GRID = np.round(np.arange(0.0, 1.61, 0.1), 2)


def robust_sd(v):
    v = np.asarray(v, float)
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if v.size else float("nan")


# ------------------------------------------------------------------------------------------------- inputs
def ds006557_files(root, seg_root, person):
    a = Path(root) / person
    return {"C": a / "ses-HFC/anat" / f"{person}_ses-HFC_acq-axi_T2w.nii.gz",
            "E": a / "ses-HFE/anat" / f"{person}_ses-HFE_acq-axi_T2w.nii.gz",
            "T": a / "ses-GE/anat" / f"{person}_ses-GE_T2w.nii.gz",
            "S": Path(seg_root) / f"{person}_ses-GE_synthseg.nii.gz"}


def guard_people(dataset, people):
    """Spec: profiles never use test people."""
    split = load_split(dataset)
    bad = [p for p in people if (set_of(split, p) or "").startswith("test")]
    if bad:
        raise LfsegError(f"refusing to fit on test people of {dataset}: {', '.join(bad)}; no profile written")
    unknown = [p for p in people if set_of(split, p) is None]
    if unknown:
        raise LfsegError(f"people not in the {dataset} split: {', '.join(unknown)}")
    return split


# ------------------------------------------------------------------------------------------------- masks
def _otsu(v):
    hist, edges = np.histogram(v, bins=256)
    c = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist); w1 = w0[-1] - w0
    m0 = np.cumsum(hist * c) / np.maximum(w0, 1)
    m1 = (np.sum(hist * c) - np.cumsum(hist * c)) / np.maximum(w1, 1)
    return c[np.argmax(w0 * w1 * (m0 - m1) ** 2)]


def head_mask(a, slice_ax=2):
    sm = ndimage.gaussian_filter(a.astype(np.float32), 1.0)
    pos = sm[sm > 0]
    m = sm > _otsu(pos[pos < np.percentile(pos, 99.5)]) * 0.5 if pos.size else np.zeros(a.shape, bool)
    lab, n = ndimage.label(m)
    if n > 1:
        m = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    out = np.zeros_like(m)
    for i in range(m.shape[slice_ax]):
        sl = [slice(None)] * 3; sl[slice_ax] = i
        out[tuple(sl)] = ndimage.binary_fill_holes(m[tuple(sl)])
    return out


def erode_in_plane(m, n, slice_ax=2):
    st = np.zeros((3, 3, 3), bool)
    c = [slice(None)] * 3; c[slice_ax] = 1
    st[tuple(c)] = ndimage.generate_binary_structure(2, 1)
    return ndimage.binary_erosion(m, st, iterations=n) if n else m


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else 0.0


# ------------------------------------------------------------------------------------------------- noise
def lag_corr(d, mask, ax, lag=1):
    sl0 = [slice(None)] * 3; sl1 = [slice(None)] * 3
    sl0[ax] = slice(0, -lag); sl1[ax] = slice(lag, None)
    m = mask[tuple(sl0)] & mask[tuple(sl1)]
    a, b = d[tuple(sl0)][m], d[tuple(sl1)][m]
    if a.size < 100:
        return float("nan")
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).mean() / np.sqrt((a * a).mean() * (b * b).mean()))


def simulate_diff(kernel, shape_c, shape_e, m_vox_ce, mask, seed=0):
    """Unit noise with `kernel` on C and on E; E's resampled onto C like the real scan. Returns d = nC - nE'."""
    rng = np.random.default_rng(seed)
    nc = unit_shaped_noise(shape_c, kernel, rng)
    ne = unit_shaped_noise(shape_e, kernel, rng)
    ne_on_c = ndimage.affine_transform(ne, m_vox_ce[:3, :3], offset=m_vox_ce[:3, 3], output_shape=shape_c, order=1,
                                       mode="constant", cval=0, prefilter=False)
    return nc - ne_on_c


def calibrate_kernel(d, mask, shape_e, m_vox_ce, rounds=2):
    """Kernel sigma (px per axis) whose simulated difference has d's lag-1 correlations; and SD(d_sim)."""
    target = [lag_corr(d, mask, ax) for ax in range(3)]
    k = [0.5, 0.5, 0.0]
    for _ in range(rounds):
        for ax in range(3):
            best = None
            for s in KERNEL_GRID:
                kk = list(k); kk[ax] = float(s)
                sim = simulate_diff(kk, d.shape, shape_e, m_vox_ce, mask)
                err = abs(lag_corr(sim, mask, ax) - target[ax])
                if best is None or err < best[0]:
                    best = (err, float(s))
            k[ax] = best[1]
    sim = simulate_diff(k, d.shape, shape_e, m_vox_ce, mask)
    sim_corr = [lag_corr(sim, mask, ax) for ax in range(3)]
    return k, robust_sd(sim[mask]), target, sim_corr


# ------------------------------------------------------------------------------------------------- per person
def choose_3t_transform(fixed, T, S):
    """3 T onto a 64 mT scan: rigid (same person), brain-masked, smoothed, multi-start (see io.register_rigid_multistart).

    An affine step was tried and dropped: it diverged for several people and never beat rigid on the consistency check.
    """
    import SimpleITK as sitk
    brain = sitk.BinaryDilate(sitk.Cast(S > 0, sitk.sitkUInt8), [6, 6, 6])
    return io.register_rigid_multistart(fixed, T, brain)[0]


def load_or_register(files, cache, redo_registration=False):
    """Read C, E, 3 T and SynthSeg; register (E -> C, 3 T -> C, 3 T -> E) or reuse the transforms cached in `cache`."""
    import SimpleITK as sitk
    cache = Path(cache); cache.mkdir(parents=True, exist_ok=True)
    C, E, T = io.read(files["C"]), io.read(files["E"]), io.read(files["T"])
    S = io.read(files["S"], sitk.sitkInt16)
    tfm_e, tfm_t, tfm_te = cache / "E_to_C.tfm", cache / "T_to_C.tfm", cache / "T_to_E.tfm"
    if not redo_registration and tfm_e.exists() and tfm_t.exists():
        tE, tT = sitk.ReadTransform(str(tfm_e)), sitk.ReadTransform(str(tfm_t))
    else:
        tE, _ = io.register(C, E, "rigid")
        tT = choose_3t_transform(C, T, S)
        sitk.WriteTransform(tE, str(tfm_e)); sitk.WriteTransform(tT, str(tfm_t))
    if not redo_registration and tfm_te.exists():
        tTE = sitk.ReadTransform(str(tfm_te))
    else:
        tTE = choose_3t_transform(E, T, S)
        sitk.WriteTransform(tTE, str(tfm_te))
    return C, E, T, S, tE, tT, tTE


def registration_gate(c, e_raw, t_raw, s, aC, aE, aT, tE, tT, tTE):
    """Spec gate: 3 T -> C and 3 T -> E -> C agree (RMS over the brain), the 3 T brain lies inside C's head, and E's
    head overlaps C's. Shared by the noise fit and the reference-label transfer."""
    s_ax = grid.slice_axis(aC)
    aC_inE, aC_inT = io.transform_matrix(tE) @ aC, io.transform_matrix(tT) @ aC
    hc = head_mask(c, s_ax)
    hT = head_mask(t_raw, grid.slice_axis(aT))
    hT_on_c = grid.resample(hT.astype(np.float32), aT, c.shape, aC_inT, order=1) > 0.5
    he_on_c = grid.resample(head_mask(e_raw, s_ax).astype(np.float32), aE, c.shape, aC_inE, order=1) > 0.5
    brain_on_c = grid.resample((s > 0).astype(np.float32), aT, c.shape, aC_inT, order=1) > 0.5
    pts = np.argwhere(brain_on_c)[::7]
    pts = (aC @ np.c_[pts, np.ones(len(pts))].T)                       # C physical
    direct = io.transform_matrix(tT) @ pts
    via = io.transform_matrix(tTE) @ io.transform_matrix(tE) @ pts
    rms = float(np.sqrt(np.mean(np.sum((direct - via)[:3] ** 2, axis=0))))
    gate = {"consistency_rms_mm": round(rms, 3),
            "brain_inside_C_head": round(float((brain_on_c & hc).sum() / max(brain_on_c.sum(), 1)), 4),
            "head_dice_3T_vs_C": round(dice(hc, hT_on_c), 4), "head_dice_E_vs_C": round(dice(hc, he_on_c), 4)}
    gate["passed"] = bool(rms <= GATE_RMS_MM and gate["brain_inside_C_head"] >= GATE_BRAIN_IN_HEAD
                          and gate["head_dice_E_vs_C"] >= 0.9)
    return gate


def measure_person(person, files, cache, redo=False, redo_registration=False):
    cache = Path(cache); cache.mkdir(parents=True, exist_ok=True)
    out_json = cache / "measure.json"
    if out_json.exists() and not redo:
        return json.loads(out_json.read_text())
    C, E, T, S, tE, tT, tTE = load_or_register(files, cache, redo_registration)
    aC, aE, aT = io.affine(C), io.affine(E), io.affine(T)
    c, e_raw, t_raw, s = io.arr(C), io.arr(E), io.arr(T), io.arr(S).astype(np.int32)
    s_ax = grid.slice_axis(aC)
    # C's grid expressed in E's and T's physical frames
    aC_inE = io.transform_matrix(tE) @ aC
    aC_inT = io.transform_matrix(tT) @ aC
    e = grid.resample(e_raw, aE, c.shape, aC_inE, order=1)
    m_vox_ce = grid.vox_map(aE, aC_inE)
    gate = registration_gate(c, e_raw, t_raw, s, aC, aE, aT, tE, tT, tTE)
    hc = head_mask(c, s_ax)
    hT = head_mask(t_raw, grid.slice_axis(aT))
    he_on_c = grid.resample(head_mask(e_raw, s_ax).astype(np.float32), aE, c.shape, aC_inE, order=1) > 0.5
    res = {"person": person, "gate": gate, "shape_C": list(c.shape), "voxel_C_mm": list(map(float, grid.spacing(aC)))}
    if not gate["passed"]:
        out_json.write_text(json.dumps(res, indent=1)); return res
    # tissue fractions on C
    tis = tissues.from_freesurfer(s, hT)
    fr = grid.resample_fractions_int(tis.astype(np.uint8), [0, 1, 2, 3, 4], aT, c.shape, aC_inT)
    core = erode_in_plane(hc, 2, s_ax)
    pure = {n: (fr[i] >= PURE) & core for i, n in ((1, "csf"), (2, "gm"), (3, "wm"), (4, "other"))}
    res["pure_voxels"] = {k: int(v.sum()) for k, v in pure.items()}
    mC, mE = float(np.median(c[pure["wm"]])), float(np.median(e[pure["wm"]]))
    cn, en = c / mC, e / mE
    d = cn - en
    noise_mask = pure["csf"] | pure["gm"] | pure["wm"]
    k, sd_sim, corr_real, corr_sim = calibrate_kernel(d, noise_mask, e_raw.shape, m_vox_ce)
    res["noise"] = {"kernel_sigma_px": k, "lag1_corr_d": corr_real, "lag1_corr_sim": corr_sim, "sd_factor": sd_sim,
                    "fraction": {}, "sigma_wm_units": {}}
    d_rel = d / np.maximum((cn + en) / 2, 0.05)
    for n in ("csf", "gm", "wm", "other"):
        if pure[n].sum() < 200:
            continue
        # per voxel: difference / local brightness (the mean of the two scans, independent of their difference), so
        # the fraction means what the generator does with it even where brightness varies (partial-volume CSF)
        frac = robust_sd(d_rel[pure[n]]) / sd_sim
        res["noise"]["fraction"][n] = frac
        res["noise"]["sigma_wm_units"][n] = frac * float(np.median(cn[pure[n]]))
    fov = ndimage.binary_erosion((c > 0) & (e > 0), iterations=2)
    air = fov & ~ndimage.binary_dilation(hc | he_on_c, iterations=4)
    if air.sum() > 2000 and np.median(c[air]) > 0:
        res["noise"]["background_sd"] = robust_sd(d[air]) / sd_sim / RAYLEIGH_SD
        res["noise"]["background_status"] = "measured"
    else:
        res["noise"]["background_status"] = "not_measured (background zeroed by the scanner or too small)"
    rng = np.random.default_rng(0)
    zs = []
    for n in ("csf", "gm", "wm"):
        if n in res["noise"]["sigma_wm_units"]:
            v = d_rel[pure[n]] / (res["noise"]["fraction"][n] * sd_sim)
            zs.append(rng.choice(v, min(len(v), 8000), replace=False))
    np.save(cache / "z.npy", np.concatenate(zs).astype(np.float32))
    # contrast
    t_on_c = grid.resample(t_raw, aT, c.shape, aC_inT, order=1)
    tn = t_on_c / float(np.median(t_on_c[pure["wm"]]))
    res["contrast"] = {"relative_to_wm": {}, "ratio_to_3T": {}}
    for n in ("csf", "gm", "wm", "other"):
        if pure[n].sum() >= 200:
            rel = float(np.median(cn[pure[n]]))
            res["contrast"]["relative_to_wm"][n] = rel
            res["contrast"]["ratio_to_3T"][n] = rel / float(np.median(tn[pure[n]]))
    # resolution, then the contrast to apply before blurring, then the PSF again with that contrast
    measured = dict(res["contrast"]["relative_to_wm"])
    res["contrast"]["measured_relative_to_wm"] = measured
    fine = _fine_inputs(t_raw, tis, aT, aC_inT, c.shape, s_ax)
    psf = fit_psf(fine, cn, fr, core, measured, s_ax)
    pre = unblur_contrast(fine, c.shape, pure, measured, psf, s_ax)
    psf = fit_psf(fine, cn, fr, core, pre, s_ax)
    res["contrast"]["relative_to_wm"] = unblur_contrast(fine, c.shape, pure, measured, psf, s_ax)
    res["resolution"] = psf
    res["sharpness"] = sharpness(cn, fr, s_ax)
    out_json.write_text(json.dumps(res, indent=1))
    return res


def fine_grid(c_shape, aC_frame, s_ax):
    f = np.array([5 if ax == s_ax else 2 for ax in range(3)], float)
    S = np.eye(4); S[:3, :3] = np.diag(1 / f); S[:3, 3] = 0.5 / f - 0.5
    return tuple(int(n * k) for n, k in zip(c_shape, f)), aC_frame @ S, f


def to_c_grid(fine, f, c_shape):
    """Fine-grid array sampled at C voxel centres (fine index = (j + 0.5) f - 0.5)."""
    return ndimage.affine_transform(fine, np.diag(f), offset=(f - 1) / 2, output_shape=c_shape, order=1,
                                    mode="nearest", prefilter=False)


def _fine_inputs(t_raw, tis, aT, aC_inT, c_shape, s_ax):
    shape_f, a_f, f = fine_grid(c_shape, aC_inT, s_ax)
    tf = grid.resample(t_raw.astype(np.float32), aT, shape_f, a_f, order=1)
    tisf = grid.resample(tis, aT, shape_f, a_f, order=0).astype(np.uint8)
    return tf, tisf, f


def _psf_sigma_fine(sip, fw, s_ax):
    sp_f = np.array([1.0 if ax == s_ax else 0.75 for ax in range(3)])     # fine-grid spacing in mm
    return np.array([fw / 2.3548 if ax == s_ax else sip for ax in range(3)]) / sp_f


def _mapped(tf, tisf, rel):
    from .apply import contrast_map
    return contrast_map(tf, tisf, {"profile": "fit", "contrast": {"status": "fitted", "relative_to_wm": rel}})


def fit_psf(fine, cn, fr, core, rel, s_ax):
    """Grid search over in-plane sigma x slice FWHM; score = MSE to C after a least-squares gain and offset."""
    tf, tisf, f = fine
    tm = _mapped(tf, tisf, rel)
    brain = ((fr[1] + fr[2] + fr[3]) >= 0.5) & core
    y = cn[brain]

    def score(x):
        A = np.stack([x[brain], np.ones(brain.sum())], 1)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        return float(np.mean((y - A @ coef) ** 2))

    nominal = score(to_c_grid(ndimage.uniform_filter(tm, size=f.astype(int), mode="nearest"), f, cn.shape))
    best = None
    for sip in PSF_SIG_MM:
        for fw in SLICE_FWHM_MM:
            msev = score(to_c_grid(ndimage.gaussian_filter(tm, _psf_sigma_fine(sip, fw, s_ax), mode="nearest",
                                                           truncate=3.0), f, cn.shape))
            if best is None or msev < best[2]:
                best = (sip, fw, msev)
    return {"psf_sigma_in_plane_mm": best[0], "slice_fwhm_mm": best[1], "mse_fitted": best[2],
            "mse_nominal": nominal, "fitted_beats_nominal": bool(best[2] < nominal)}


def unblur_contrast(fine, c_shape, pure, measured, psf, s_ax, iters=5):
    """Pre-blur tissue contrast that reproduces the measured (blurred) medians after PSF + sampling.

    The medians read off the real 64 mT scan already include partial volume through the PSF; thin structures (CSF in
    sulci) lose brightness to their neighbours. Applying them before blurring would lose it twice, so this solves
    for the values to apply by fixed-point iteration: r <- r * measured / simulated.
    """
    tf, tisf, f = fine
    sig = _psf_sigma_fine(psf["psf_sigma_in_plane_mm"], psf["slice_fwhm_mm"], s_ax)
    r = dict(measured)
    for _ in range(iters):
        sim = to_c_grid(ndimage.gaussian_filter(_mapped(tf, tisf, r), sig, mode="nearest", truncate=3.0), f, c_shape)
        sim = sim / float(np.median(sim[pure["wm"]]))
        for n in measured:
            if n != "wm":
                r[n] = float(r[n] * measured[n] / max(float(np.median(sim[pure[n]])), 1e-6))
    return r


def sharpness(img_wm_units, fr, s_ax):
    """Mean in-plane gradient magnitude on the brain boundary band (brain fraction 0.25-0.75), WM units / voxel."""
    brain = fr[1] + fr[2] + fr[3]
    band = (brain > 0.25) & (brain < 0.75)
    g = 0
    for ax in range(3):
        if ax != s_ax:
            g = g + ndimage.sobel(img_wm_units, axis=ax) ** 2 / 64
    return float(np.mean(np.sqrt(g)[band])) if band.any() else float("nan")


# ------------------------------------------------------------------------------------------------- aggregate
def _agg(values, seed=0):
    v = [x for x in values if x is not None and np.isfinite(x)]
    if not v:
        return None
    med, lo, hi = bootstrap_ci(v, stat=np.median, seed=seed)
    out = {"value": round(med, 5), "ci": [round(lo, 5), round(hi, 5)], "n_people": len(v)}
    if med and (hi - lo) / 2 > 0.25 * abs(med):
        out["warning"] = f"95 % CI wider than +-25 % of the value ({len(v)} people)"
    return out


def distribution_test(zs):
    """Leave-one-person-out mean log-likelihood per voxel: Gaussian vs Student-t (location 0)."""
    ll = {"gaussian": [], "student_t": []}
    nus = []
    for i in range(len(zs)):
        train = np.concatenate([z for j, z in enumerate(zs) if j != i])
        test = zs[i]
        sd = float(np.sqrt(np.mean(train ** 2)))
        ll["gaussian"].append(float(np.mean(stats.norm.logpdf(test, 0, sd))))
        nu, _, sc = stats.t.fit(train, floc=0)
        nus.append(nu)
        ll["student_t"].append(float(np.mean(stats.t.logpdf(test, nu, 0, sc))))
    mg, mt = float(np.mean(ll["gaussian"])), float(np.mean(ll["student_t"]))
    fam = "student_t" if mt > mg and np.median(nus) > 2.05 else "gaussian"
    out = {"family": fam, "heldout_loglik_per_voxel": {"gaussian": round(mg, 5), "student_t": round(mt, 5)},
           "note": "on standardized rescan differences; leave-one-person-out"}
    if fam == "student_t":
        out["nu"] = _agg(nus)
    return out


def aggregate(measures, name, zs=None, meta=None):
    ok = [m for m in measures if m.get("gate", {}).get("passed")]
    if not ok:
        raise LfsegError("no person passed the registration gate")
    g = lambda f: [f(m) for m in ok]                                           # noqa: E731
    frac = {n: _agg(g(lambda m: m["noise"]["fraction"].get(n))) for n in ("csf", "gm", "wm", "other")}
    bg_vals = g(lambda m: m["noise"].get("background_sd"))
    bg = _agg(bg_vals)
    if bg is None:
        bg = dict(_agg(g(lambda m: m["noise"]["sigma_wm_units"].get("wm"))),
                  status="not measured: background zeroed by the scanner; set to the white-matter noise SD")
    kern = {k: _agg(g(lambda m: m["noise"]["kernel_sigma_px"][i])) for i, k in
            enumerate(("in_plane_0", "in_plane_1", "slice"))}
    rel = {n: _agg(g(lambda m: m["contrast"]["relative_to_wm"].get(n))) for n in ("csf", "gm", "wm", "other")}
    r3 = {n: _agg(g(lambda m: m["contrast"]["ratio_to_3T"].get(n))) for n in ("csf", "gm", "wm", "other")}
    meas = {n: _agg(g(lambda m: m["contrast"].get("measured_relative_to_wm", m["contrast"]["relative_to_wm"]).get(n)))
            for n in ("csf", "gm", "wm", "other")}
    psf = _agg(g(lambda m: m["resolution"]["psf_sigma_in_plane_mm"]))
    fw = _agg(g(lambda m: m["resolution"]["slice_fwhm_mm"]))
    beats = g(lambda m: m["resolution"]["fitted_beats_nominal"])
    mse_f = float(np.mean(g(lambda m: m["resolution"]["mse_fitted"])))
    mse_n = float(np.mean(g(lambda m: m["resolution"]["mse_nominal"])))
    vox = ok[0]["voxel_C_mm"]
    s_ax = int(np.argmax(vox))
    ip = [v for i, v in enumerate(vox) if i != s_ax]
    use_fitted = mse_f < mse_n
    prof = {
        "profile": name, "version": (meta or {}).get("version", "1"),
        "scanner": (meta or {}).get("scanner", ""), "sequence": (meta or {}).get("sequence", ""),
        "voxel_mm": {"in_plane": [round(x, 3) for x in ip], "slice": round(vox[s_ax], 3)},
        "slice_orientation": "axial",
        "units": "brightness in units of the white-matter median; noise SDs are per real/imaginary channel; "
                 "kernel in output voxels (in_plane_0/1 = the two in-plane axes in array order); PSF in mm",
        "noise": {"fraction_of_brightness": frac, "background_sd": bg, "kernel_sigma_px": kern,
                  "distribution": distribution_test(zs) if zs else {"family": "gaussian"}},
        "resolution": {"psf_sigma_in_plane_mm": psf if use_fitted else round(ip[0] / 2.3548, 4),
                       "slice_fwhm_mm": fw if use_fitted else round(vox[s_ax], 3),
                       "status": "fitted" if use_fitted else "nominal (fitted PSF did not beat box averaging)",
                       "mean_mse": {"fitted": round(mse_f, 6), "nominal": round(mse_n, 6)},
                       "people_where_fitted_beats_nominal": f"{sum(beats)}/{len(beats)}"},
        "contrast": {"status": "fitted", "relative_to_wm": rel, "measured_relative_to_wm": meas, "ratio_to_3T": r3,
                     "note": "relative_to_wm is applied before the PSF; measured_relative_to_wm is what the real scan "
                             "shows after it (partial volume); ratio_to_3T is measured, both scans on C's grid",
                     "source_3T": (meta or {}).get("source_3T", "")},
        "provenance": provenance(measures, meta),
    }
    warn = []
    for path, v in _walk(prof):
        if isinstance(v, dict) and "warning" in v:
            warn.append(f"{path}: {v['warning']}")
    prof["provenance"]["warnings"] = warn
    return prof


def _walk(d, p=""):
    if isinstance(d, dict):
        yield p, d
        for k, v in d.items():
            yield from _walk(v, f"{p}.{k}" if p else k)


def provenance(measures, meta):
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    ds = (meta or {}).get("dataset")
    return {"datasets": [ds] if ds else [], "people": [m["person"] for m in measures if m["gate"]["passed"]],
            "excluded": {m["person"]: f"registration gate {m['gate']}" for m in measures if not m["gate"]["passed"]},
            "split_file_sha256": file_hash(SPLITS / f"{ds}.json")[:16] if ds else None,
            "git_commit": git, "date": dt.date.today().isoformat(), "code": "noise_model.fit"}


# ------------------------------------------------------------------------------------------------- driver
def _measure_one(args):
    person, files, cache, redo, redo_reg = args
    try:
        return measure_person(person, files, cache, redo, redo_reg)
    except Exception as e:      # report, don't kill the pool
        return {"person": person, "gate": {"passed": False}, "error": repr(e)}


def fit_ds006557(people, name="hyperfine_swoop_64mT_T2", workers=6, redo=False, out=None, redo_registration=False):
    guard_people("ds006557", people)
    cfg = load_paths()
    root, seg = dataset_path("ds006557", cfg), dataset_path("ds006557_synthseg", cfg)
    cache = data_root(cfg) / "noise_model" / "ds006557"
    jobs = [(p, ds006557_files(root, seg, p), cache / p, redo, redo_registration) for p in people]
    if workers > 1:
        from multiprocessing import get_context
        with get_context("spawn").Pool(workers) as pool:
            measures = pool.map(_measure_one, jobs)
    else:
        measures = [_measure_one(j) for j in jobs]
    zs = [np.load(cache / m["person"] / "z.npy") for m in measures if m.get("gate", {}).get("passed")]
    meta = {"dataset": "ds006557", "scanner": "Hyperfine Swoop 64 mT (ds006557 scanners C and E)",
            "sequence": "axial T2 (FSE), 1.5 x 1.5 x 5 mm", "source_3T": "GE Premier 3 T T2 (ses-GE)"}
    prof = aggregate(measures, name, zs, meta)
    if out:
        from .profile import save_profile
        save_profile(prof, out)
    return prof, measures


# ------------------------------------------------------------------------------------------------- no 3 T (hand)
def psf_from_edge(profile, spacing_mm):
    """Gaussian sigma (mm) of the line-spread function from a 1-D edge-spread profile across a sharp phantom edge."""
    from scipy.optimize import curve_fit
    y = np.asarray(profile, float)
    x = np.arange(len(y)) * spacing_mm
    lo, hi = np.median(y[: max(2, len(y) // 5)]), np.median(y[-max(2, len(y) // 5):])
    f = lambda x, x0, s: lo + (hi - lo) * 0.5 * (1 + __import__("scipy.special").special.erf((x - x0) / (s * np.sqrt(2))))  # noqa
    (x0, s), _ = curve_fit(f, x, y, p0=[x[len(x) // 2], spacing_mm])
    return abs(float(s))


def fit_repeats(name, a, b, affine, edge=None, edge_spacing_mm=None, meta=None):
    """Profile from two back-to-back scans of the same object on one scanner (no registration, no 3 T): noise (one
    fraction for every tissue), kernel, background; PSF from a phantom edge if given, else nominal. Contrast is
    marked not fitted."""
    from .profile import nominal, validate
    s_ax = grid.slice_axis(affine)
    obj = head_mask(a, s_ax)
    core = erode_in_plane(obj, 2, s_ax)
    ref = float(np.median(a[core]))
    an, bn = a / ref, b / ref
    d = an - bn
    eye = np.eye(4)
    k, sd_sim, corr_real, _ = calibrate_kernel(d, core, a.shape, eye)
    sig = robust_sd(d[core]) / sd_sim
    frac = sig / float(np.median(an[core]))
    air = ~ndimage.binary_dilation(obj, iterations=4) & (a > 0)
    vox = grid.spacing(affine)
    p = nominal(name, (*[v for i, v in enumerate(vox) if i != s_ax], vox[s_ax]))
    p["scanner"] = (meta or {}).get("scanner", "")
    p["sequence"] = (meta or {}).get("sequence", "")
    p["noise"]["fraction_of_brightness"] = {t: round(frac, 5) for t in ("csf", "gm", "wm", "other")}
    p["noise"]["background_sd"] = (round(robust_sd(d[air]) / sd_sim / RAYLEIGH_SD, 5) if air.sum() > 2000
                                   else {"value": round(sig, 5), "status": "not measured; set to the object noise SD"})
    p["noise"]["kernel_sigma_px"] = {"in_plane_0": k[0], "in_plane_1": k[1], "slice": k[2]}
    if edge is not None:
        p["resolution"]["psf_sigma_in_plane_mm"] = round(psf_from_edge(edge, edge_spacing_mm), 4)
        p["resolution"]["status"] = "fitted from a phantom edge (in-plane); slice profile nominal"
    p["contrast"] = {"status": "not_fitted", "relative_to_wm": None}
    p["provenance"] = {"datasets": [(meta or {}).get("dataset", "")], "people": [], "note": "repeat scans only"}
    return validate(p)
