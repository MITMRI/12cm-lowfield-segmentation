import json
import os
import time

import numpy as np
import pytest

from lfseg import LfsegError, REPO
from noise_model import augment as aug, fit, grid, tissues
from noise_model.apply import Jitter, Stages, generate
from noise_model.profile import load_profile, nominal, save_profile, validate


def phantom(n=96, spacing=1.0):
    z, y, x = np.mgrid[:n, :n, :n]
    c = n / 2
    r = np.sqrt((x - c) ** 2 + (y - c) ** 2 + (z - c) ** 2) * spacing
    t = np.zeros(r.shape, np.uint8)
    t[r < 44] = tissues.OTHER; t[r < 40] = tissues.GM; t[r < 30] = tissues.WM; t[r < 10] = tissues.CSF
    img = np.choose(t, [0, 3.0, 1.5, 1.0, 0.7]).astype(np.float32) * 100
    lab = np.zeros(r.shape, np.int16); lab[r < 10] = 1; lab[(r >= 10) & (r < 14) & (x > c)] = 2
    return img, t, lab, np.diag([spacing] * 3 + [1.0])


def fitted_profile(**kw):
    p = nominal(**kw)
    p["contrast"] = {"status": "fitted", "relative_to_wm": {"csf": 1.8, "gm": 1.2, "wm": 1.0, "other": 0.8}}
    return p


# --- profile format ---------------------------------------------------------------------------------------------
def test_missing_field_is_named(tmp_path):
    p = nominal(); del p["noise"]["kernel_sigma_px"]
    with pytest.raises(LfsegError, match="noise.kernel_sigma_px"):
        validate(p)


def test_profile_round_trip(tmp_path):
    save_profile(nominal("x"), tmp_path / "x.json")
    assert load_profile(tmp_path / "x.json")["profile"] == "x"


# --- input checks -----------------------------------------------------------------------------------------------
def test_input_checks():
    img, t, lab, aff = phantom(24)
    with pytest.raises(LfsegError, match="affine"):
        generate(img, aff, nominal(), labels=lab, label_affine=aff * 1.01, stages=Stages(contrast=False))
    with pytest.raises(LfsegError, match="non-integer"):
        generate(img, aff, nominal(), labels=lab + 0.5, stages=Stages(contrast=False))
    with pytest.raises(LfsegError, match="negative"):
        generate(img - 1000, aff, nominal(), stages=Stages(contrast=False))
    bad = img.copy(); bad[0, 0, 0] = np.nan
    with pytest.raises(LfsegError, match="NaN"):
        generate(bad, aff, nominal(), stages=Stages(contrast=False))


# --- generation -------------------------------------------------------------------------------------------------
def test_output_geometry_labels_and_non_negative():
    img, t, lab, aff = phantom(96)
    x, l, a, info = generate(img, aff, fitted_profile(), labels=lab, tissue=t, seed=1)
    assert np.allclose(grid.spacing(a), [1.5, 1.5, 5.0])
    assert x.shape == l.shape and x.shape == (64, 64, 19)
    assert set(np.unique(l)) <= set(np.unique(lab))
    assert x.min() >= 0
    assert abs(info["label_volume_change_pct"][1]) < 10


def test_small_structure_warning():
    img, t, lab, aff = phantom(96)
    tiny = np.zeros_like(lab); tiny[48, 48, 47:49] = 3
    _, _, _, info = generate(img, aff, fitted_profile(), labels=tiny, tissue=t, stages=Stages(noise=False))
    assert any("label 3" in w for w in info["warnings"])


def test_contrast_targets():
    img, t, lab, aff = phantom(96)
    x, _, a, _ = generate(img, aff, fitted_profile(), tissue=t, stages=Stages(noise=False, blur=False))
    fr = grid.resample_fractions_int(t, [0, 1, 2, 3, 4], aff, x.shape, a)
    for i, target in ((1, 1.8), (2, 1.2), (3, 1.0), (4, 0.8)):
        assert np.median(x[fr[i] == 1]) == pytest.approx(target, rel=0.02)


def test_contrast_refused_without_fit():
    img, t, _, aff = phantom(24)
    with pytest.raises(LfsegError, match="no fitted contrast"):
        generate(img, aff, nominal(), tissue=t)


def test_reproducible_with_seed():
    img, t, lab, aff = phantom(48)
    a = generate(img, aff, fitted_profile(), labels=lab, tissue=t, seed=7)[0]
    b = generate(img, aff, fitted_profile(), labels=lab, tissue=t, seed=7)[0]
    c = generate(img, aff, fitted_profile(), labels=lab, tissue=t, seed=8)[0]
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_noise_only_keeps_grid():
    img, t, _, aff = phantom(48)
    st = Stages(contrast=False, blur=False, resample=False, noise=True)
    x = generate(img, aff, nominal(noise_fraction=0.05), tissue=t, stages=st, seed=0)[0]
    assert x.shape == img.shape
    inside = t == tissues.WM
    assert np.median(x[inside] - img[inside]) == pytest.approx(0, abs=1.0)


def test_gaussian_baseline():
    img, t, _, aff = phantom(48)
    x = generate(img, aff, stages=Stages(baseline="gaussian", gaussian_sd=5.0), seed=0)[0]
    inside = t == tissues.WM
    assert x.shape == img.shape and x.min() >= 0
    assert np.std(x[inside] - img[inside]) == pytest.approx(5.0, rel=0.05)


def test_noise_follows_brightness():
    img, t, _, aff = phantom(96)
    p = fitted_profile(noise_fraction=0.1)
    p["noise"]["fraction_of_brightness"] = {"csf": 0.08, "gm": 0.12, "wm": 0.15, "other": 0.2}
    st = Stages(blur=False)
    draws = np.stack([generate(img, aff, p, tissue=t, stages=st, seed=s)[0] for s in range(40)])
    clean = generate(img, aff, p, tissue=t, stages=Stages(blur=False, noise=False))[0]
    fr = grid.resample_fractions_int(t, [0, 1, 2, 3, 4], aff, clean.shape, generate(img, aff, p, tissue=t, stages=st)[2])
    for i, n in ((1, "csf"), (2, "gm"), (3, "wm"), (4, "other")):
        m = fr[i] == 1
        meas = np.median(draws.std(0, ddof=1)[m] / clean[m])
        assert meas == pytest.approx(p["noise"]["fraction_of_brightness"][n], rel=0.05), n


# --- augmentation -----------------------------------------------------------------------------------------------
def test_augmentation_fresh_draws_and_jitter():
    img, t, lab, aff = phantom(48)
    p = fitted_profile()
    prep = aug.prepare(img, aff, lab, t, p)
    rng = np.random.default_rng(0)
    a, _ = aug.augment(prep, p, rng)
    b, _ = aug.augment(prep, p, rng)
    assert not np.array_equal(a, b) and a.shape == prep.image.shape
    js = [aug.draw_jitter(rng)["noise"] for _ in range(1000)]
    assert min(js) >= 0.8 and max(js) <= 1.2


@pytest.mark.skipif(not os.environ.get("NOISE_BENCH"), reason="timing benchmark; set NOISE_BENCH=1")
def test_speed_256():
    img, t, lab, aff = phantom(256)
    ts = []
    for s in range(5):
        t0 = time.perf_counter(); generate(img, aff, fitted_profile(kernel_px=(0.6, 0.6, 0)), labels=lab, tissue=t, seed=s)
        ts.append(time.perf_counter() - t0)
    assert np.median(ts) < 1.0


# --- fitting pieces ---------------------------------------------------------------------------------------------
def test_noise_sd_scaling_on_synthetic_pair():
    rng = np.random.default_rng(0)
    shape = (64, 64, 16)
    a = 1.0 + 0.1 * rng.standard_normal(shape)
    b = 1.0 + 0.1 * rng.standard_normal(shape)
    mask = np.ones(shape, bool)
    k, sd_sim, *_ = fit.calibrate_kernel(a - b, mask, shape, np.eye(4), rounds=1)
    assert fit.robust_sd((a - b)[mask]) / sd_sim == pytest.approx(0.1, abs=0.005)
    assert max(k) <= 0.2


def test_kernel_recovered():
    from noise_model.apply import unit_shaped_noise
    rng = np.random.default_rng(1)
    shape = (80, 80, 20)
    a = unit_shaped_noise(shape, [0.8, 0.5, 0], rng); b = unit_shaped_noise(shape, [0.8, 0.5, 0], rng)
    k, *_ = fit.calibrate_kernel(a - b, np.ones(shape, bool), shape, np.eye(4))
    assert k[0] == pytest.approx(0.8, abs=0.15) and k[1] == pytest.approx(0.5, abs=0.15)


def test_test_person_refused():
    with pytest.raises(LfsegError, match="sub-HYPE20"):
        fit.guard_people("ds006557", ["sub-HYPE01", "sub-HYPE20"])


def test_psf_from_edge():
    from scipy.special import erf
    x = np.arange(60) * 0.5
    edge = 10 + 90 * 0.5 * (1 + erf((x - 15) / (1.2 * np.sqrt(2))))
    assert fit.psf_from_edge(edge, 0.5) == pytest.approx(1.2, rel=0.02)


def test_fit_from_repeats_has_no_contrast():
    img, t, _, aff = phantom(64)
    aff = np.diag([1.5, 1.5, 5.0, 1.0])
    rng = np.random.default_rng(2)
    a = np.abs(img + 8 * rng.standard_normal(img.shape)); b = np.abs(img + 8 * rng.standard_normal(img.shape))
    p = fit.fit_repeats("rep", a.astype(np.float32), b.astype(np.float32), aff)
    assert p["contrast"]["status"] == "not_fitted"
    assert p["noise"]["fraction_of_brightness"]["wm"] > 0
    with pytest.raises(LfsegError, match="no fitted contrast"):
        generate(img, aff, p, tissue=t)


def test_apply_cli_refuses_repo_output(tmp_path):
    from noise_model.cli import main
    import nibabel as nib
    img, t, _, aff = phantom(24)
    nib.save(nib.Nifti1Image(img, aff), str(tmp_path / "i.nii.gz"))
    save_profile(nominal("x"), tmp_path / "x.json")
    rc = main(["apply", "--profile", str(tmp_path / "x.json"), "--image", str(tmp_path / "i.nii.gz"),
               "--no-contrast", "--out-image", str(REPO / "out.nii.gz")])
    assert rc == 2 and not (REPO / "out.nii.gz").exists()


def test_png_writer_roundtrip(tmp_path):
    import struct, zlib
    from noise_model.figures import write_png
    img = (np.arange(5 * 7 * 3) % 256).astype(np.uint8).reshape(5, 7, 3)
    p = tmp_path / "x.png"
    write_png(p, img)
    b = p.read_bytes()
    assert b[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", b[16:24])
    assert (w, h) == (7, 5)
    i = b.index(b"IDAT"); n = struct.unpack(">I", b[i - 4:i])[0]
    raw = zlib.decompress(b[i + 4:i + 4 + n])
    rows = [raw[r * (1 + 21) + 1:(r + 1) * (1 + 21)] for r in range(5)]
    assert np.array_equal(np.frombuffer(b"".join(rows), np.uint8).reshape(5, 7, 3), img)


def test_figures_refuse_repo_output():
    from lfseg import REPO, LfsegError
    from noise_model.figures import overlay_person
    with pytest.raises(LfsegError, match="outside the repo"):
        overlay_person("sub-HYPE00", {}, "/nonexistent", REPO / "figs")


def test_student_t_noise_matches_fit_conventions():
    """Rescan-difference robust SD is sqrt(2), tails are heavy, and neighbour correlation matches Gaussian noise."""
    from scipy import stats
    from noise_model.apply import unit_shaped_noise
    rng = np.random.default_rng(3)
    k, shape = [0.8, 0.7, 0.4], (64, 64, 32)
    a, b = (unit_shaped_noise(shape, k, rng, "student_t", 4.5) for _ in range(2))
    assert abs(fit.robust_sd((a - b).ravel()) / np.sqrt(2) - 1) < 0.03
    assert stats.kurtosis(a.ravel()) > 1.0                      # Gaussian: 0
    g = unit_shaped_noise(shape, k, rng)
    assert abs(fit.robust_sd(g.ravel()) - 1) < 0.03
    m = np.ones(shape, bool)
    assert abs(fit.lag_corr(a, m, 0) - fit.lag_corr(g, m, 0)) < 0.05


def test_blur_crop_matches_full():
    from scipy import ndimage
    from noise_model.apply import blur
    img = np.zeros((60, 60, 40), np.float32)
    img[20:40, 15:45, 10:30] = np.random.default_rng(0).random((20, 30, 20))
    prof = fitted_profile()
    aff = np.diag([1.0, 1.0, 1.0, 1.0])
    out = blur(img, aff, prof)
    from noise_model import grid
    from noise_model.profile import value
    _, s_ax = grid.axis_voxel_mm(prof, aff)
    sig = [value(prof["resolution"]["slice_fwhm_mm"]) / 2.3548 if ax == s_ax
           else value(prof["resolution"]["psf_sigma_in_plane_mm"]) for ax in range(3)]
    ref = ndimage.gaussian_filter(img, sig, mode="constant", truncate=3.0)
    assert np.allclose(out, ref, atol=1e-6)
