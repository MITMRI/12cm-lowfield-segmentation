"""Numeric fit check (spec: Numeric fit check).

Person-level cross-validation on the training split: for each fold, a profile is fitted on the other people; for
each held-out person, two scans are generated from their own 3 T (resampled onto their 64 mT scanner C's grid) and
measured exactly like the real pair. Compared per tissue: noise SD fraction, lag-1 neighbour correlation (in-plane),
noise half-power frequency, contrast (tissue / WM median), and edge sharpness. A row passes when the mean over
held-out people of the generated value is within 10 % of the real one.
"""
import json
from pathlib import Path

import numpy as np

from lfseg import LfsegError
from lfseg.config import data_root, dataset_path, load_paths
from . import grid, io, tissues
from .apply import Stages, generate, unit_shaped_noise
from .fit import (PURE, aggregate, ds006557_files, erode_in_plane, fine_grid, guard_people, head_mask, lag_corr,
                  robust_sd, sharpness)
from .profile import value

TOL = 0.10


def half_power_freq(d, mask, s_ax):
    """In-plane radially averaged power spectrum of d (masked, per slice); frequency (cycles/voxel) below which half
    the power lies."""
    p, n = None, 0
    for i in range(d.shape[s_ax]):
        sl = [slice(None)] * 3; sl[s_ax] = i
        m = mask[tuple(sl)]
        if m.sum() < 200:
            continue
        x = np.where(m, d[tuple(sl)] - d[tuple(sl)][m].mean(), 0)
        ps = np.abs(np.fft.fft2(x)) ** 2
        p = ps if p is None else p + ps
        n += 1
    if p is None:
        return float("nan")
    fy, fx = [np.fft.fftfreq(k) for k in p.shape]
    r = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2).ravel()
    order = np.argsort(r)
    c = np.cumsum(p.ravel()[order])
    return float(r[order][np.searchsorted(c, c[-1] / 2)])


def context(person, files, cache):
    import SimpleITK as sitk
    C, T = io.read(files["C"]), io.read(files["T"])
    S = io.read(files["S"], sitk.sitkInt16)
    tT = sitk.ReadTransform(str(Path(cache) / "T_to_C.tfm"))
    aC, aT = io.affine(C), io.affine(T)
    c, t, s = io.arr(C), io.arr(T), io.arr(S).astype(np.int32)
    s_ax = grid.slice_axis(aC)
    aC_inT = io.transform_matrix(tT) @ aC
    hT = head_mask(t, grid.slice_axis(aT))
    tis = tissues.from_freesurfer(s, hT).astype(np.uint8)
    fr = grid.resample_fractions_int(tis, [0, 1, 2, 3, 4], aT, c.shape, aC_inT)
    core = erode_in_plane(head_mask(c, s_ax), 2, s_ax)
    pure = {n: (fr[i] >= PURE) & core for i, n in ((1, "csf"), (2, "gm"), (3, "wm"), (4, "other"))}
    shape_f, a_f, _ = fine_grid(c.shape, aC_inT, s_ax)
    tf = grid.resample(t.astype(np.float32), aT, shape_f, a_f, order=1)
    tisf = grid.resample(tis, aT, shape_f, a_f, order=0).astype(np.uint8)
    return {"c": c, "fr": fr, "pure": pure, "s_ax": s_ax, "tf": np.clip(tf, 0, None), "tisf": tisf, "a_f": a_f,
            "aC_inT": aC_inT}


def measure_generated(ctx, profile, seeds=(1, 2)):
    tg = (ctx["c"].shape, ctx["aC_inT"])
    g = [generate(ctx["tf"], ctx["a_f"], profile, tissue=ctx["tisf"], seed=s, target_grid=tg)[0] for s in seeds]
    pure, s_ax = ctx["pure"], ctx["s_ax"]
    wm = float(np.median(g[0][pure["wm"]]))
    g = [x / wm for x in g]
    d = g[0] - g[1]
    nm = pure["csf"] | pure["gm"] | pure["wm"]
    out = {"noise_fraction": {}, "contrast": {}}
    for n in ("csf", "gm", "wm"):
        if pure[n].sum() >= 200:
            loc = np.maximum((g[0] + g[1])[pure[n]] / 2, 0.05)          # same estimator as the fit
            out["noise_fraction"][n] = robust_sd(d[pure[n]] / loc) / np.sqrt(2)
    for n in ("csf", "gm", "other"):
        if pure[n].sum() >= 200:
            out["contrast"][n] = float(np.median(g[0][pure[n]]))
    ip = [ax for ax in range(3) if ax != s_ax]
    out["lag1_corr"] = {f"in_plane_{i}": lag_corr(d, nm, ax) for i, ax in enumerate(ip)}
    out["half_power_freq"] = half_power_freq(d, nm, s_ax)
    out["sharpness"] = sharpness(g[0], ctx["fr"], s_ax)
    return out


def measure_real(m, ctx):
    """Real values for one person from their fitted measurements (noise correlation and spectrum implied by their
    calibrated kernel, i.e. corrected for the rescan's resampling)."""
    s_ax = ctx["s_ax"]
    rng = np.random.default_rng(0)
    n = unit_shaped_noise(ctx["c"].shape, m["noise"]["kernel_sigma_px"], rng)
    nm = ctx["pure"]["csf"] | ctx["pure"]["gm"] | ctx["pure"]["wm"]
    ip = [ax for ax in range(3) if ax != s_ax]
    return {"noise_fraction": {k: v for k, v in m["noise"]["fraction"].items() if k != "other"},
            "contrast": {k: v for k, v in m["contrast"].get("measured_relative_to_wm",
                                                         m["contrast"]["relative_to_wm"]).items() if k != "wm"},
            "lag1_corr": {f"in_plane_{i}": lag_corr(n, nm, ax) for i, ax in enumerate(ip)},
            "half_power_freq": half_power_freq(n, nm, s_ax), "sharpness": m["sharpness"]}


def flat(d, p=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from flat(v, f"{p}{k}.")
        else:
            yield f"{p}{k}", v


def run_check(people, dataset="ds006557", folds=5, profile_override=None):
    guard_people(dataset, people)
    cfg = load_paths()
    root, seg = dataset_path("ds006557", cfg), dataset_path("ds006557_synthseg", cfg)
    cache = data_root(cfg) / "noise_model" / dataset
    measures = {}
    for p in people:
        f = cache / p / "measure.json"
        if not f.exists():
            raise LfsegError(f"no measurements for {p}; run `noise_model fit` first")
        measures[p] = json.loads(f.read_text())
    ok = [p for p in people if measures[p]["gate"].get("passed")]
    rows = {}
    fold_of = {p: i % folds for i, p in enumerate(ok)}
    for k in range(folds):
        train = [p for p in ok if fold_of[p] != k]
        test = [p for p in ok if fold_of[p] == k]
        prof = profile_override or aggregate([measures[p] for p in train], f"cv{k}",
                                             [np.load(cache / p / "z.npy") for p in train], {"dataset": dataset})
        for p in test:
            ctx = context(p, ds006557_files(root, seg, p), cache / p)
            gen, real = dict(flat(measure_generated(ctx, prof))), dict(flat(measure_real(measures[p], ctx)))
            for q in real:
                if q in gen and np.isfinite(gen[q]) and np.isfinite(real[q]):
                    rows.setdefault(q, []).append((p, gen[q], real[q]))
    table = []
    for q, v in rows.items():
        g, r = float(np.mean([x[1] for x in v])), float(np.mean([x[2] for x in v]))
        rel = abs(g - r) / abs(r) if r else float("inf")
        table.append({"quantity": q, "people": len(v), "generated": g, "real": r, "rel_diff": rel,
                      "pass": bool(rel <= TOL), "per_person": [[p, round(a, 4), round(b, 4)] for p, a, b in v]})
    return table


def markdown(table, title="Numeric fit check"):
    lines = [f"# {title}", "", "Mean over held-out people (person-level 5-fold cross-validation on the training split); "
             f"a row passes when generated is within {int(TOL * 100)} % of real. Numbers only.", "",
             "| Quantity | People | Generated | Real | Difference | Pass |", "|---|---|---|---|---|---|"]
    for r in table:
        lines.append(f"| {r['quantity']} | {r['people']} | {r['generated']:.4f} | {r['real']:.4f} | "
                     f"{r['rel_diff'] * 100:.1f} % | {'pass' if r['pass'] else '**fail**'} |")
    return "\n".join(lines) + "\n"
