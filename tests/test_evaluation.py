import json
import math

import numpy as np
import pytest
from scipy import stats as sps

from lfseg import LfsegError
from lfseg.evaluation import metrics, report, runlog, stats


def cube(shape, lo, hi):
    a = np.zeros(shape, bool)
    a[tuple(slice(l, h) for l, h in zip(lo, hi))] = True
    return a


# --- metrics --------------------------------------------------------------------------------------------------
def test_dice_shifted_cubes():
    a = cube((30, 30, 30), (5, 5, 5), (15, 15, 15))
    b = cube((30, 30, 30), (7, 5, 5), (17, 15, 15))
    assert metrics.dice(a, b) == pytest.approx(0.8)
    assert metrics.dice(a, a) == 1.0


def test_hd95_known_distance_and_spacing():
    a = cube((20, 20, 20), (5, 2, 2), (6, 18, 18))          # one-voxel-thick plates 3 voxels apart along x
    b = cube((20, 20, 20), (8, 2, 2), (9, 18, 18))
    assert metrics.hd95(a, b, (1, 1, 1)) == pytest.approx(3.0)
    assert metrics.hd95(a, b, (2, 1, 1)) == pytest.approx(6.0)
    assert metrics.hd95(a, a, (1, 1, 1)) == 0.0


def test_sphere_dice_close_to_analytic():
    z, y, x = np.mgrid[:80, :80, :80]
    a = (x - 40) ** 2 + (y - 40) ** 2 + (z - 40) ** 2 <= 20 ** 2
    b = (x - 44) ** 2 + (y - 40) ** 2 + (z - 40) ** 2 <= 20 ** 2
    d, r = 4, 20                                             # overlap of two spheres, radius r, centres d apart
    lens = math.pi * (4 * r + d) * (2 * r - d) ** 2 / 12
    assert metrics.dice(a, b) == pytest.approx(lens / (4 / 3 * math.pi * r ** 3), abs=0.01)


def test_empty_structure_rules():
    e = np.zeros((10, 10, 10), bool)
    s = cube((10, 10, 10), (2, 2, 2), (5, 5, 5))
    assert metrics.dice(e, e) is None and metrics.hd95(e, e, (1, 1, 1)) is None
    assert metrics.dice(e, s) == 0 and math.isinf(metrics.hd95(e, s, (1, 1, 1)))


def test_evaluate_arrays_volumes_and_groups():
    ref = np.zeros((20, 20, 20), np.int16); ref[2:6, 2:6, 2:6] = 1; ref[10:14, 10:14, 10:14] = 2
    pred = ref.copy(); pred[10:14, 10:14, 10:14] = 0                # class 2 missed
    rows = {r["class"]: r for r in metrics.evaluate_arrays(pred, ref, (1, 1, 2), {"a": 1, "b": 2, "c": 3},
                                                          {"total": [1, 2]})}
    assert rows["a"]["dice"] == 1 and rows["a"]["ref_ml"] == pytest.approx(0.128)
    assert rows["b"]["dice"] == 0 and math.isinf(rows["b"]["hd95_mm"]) and rows["b"]["miss"]
    assert rows["c"]["dice"] is None
    assert rows["total"]["dice"] == pytest.approx(2 * 64 / (64 + 128))
    assert rows["total"]["vol_err_pct"] == pytest.approx(-50)


def test_grid_mismatch_stops(nifti):
    a = nifti("sub-1_pred.nii.gz", np.zeros((5, 5, 5)))
    b = nifti("sub-1_ref.nii.gz", np.zeros((5, 5, 5)), spacing=(1, 1, 1.01))
    with pytest.raises(LfsegError, match="grids differ for sub-1"):
        metrics.evaluate_files(a, b, {"x": 1}, who="sub-1")


# --- stats ----------------------------------------------------------------------------------------------------
def test_bootstrap_reproducible_and_contains_mean():
    x = np.random.default_rng(1).normal(0.8, 0.05, 12)
    assert stats.bootstrap_ci(x, seed=3) == stats.bootstrap_ci(x, seed=3)
    m, lo, hi = stats.bootstrap_ci(x, seed=3)
    assert lo < m < hi and m == pytest.approx(x.mean())


def test_paired_compare_matches_scipy():
    rng = np.random.default_rng(0)
    a = {f"p{i}": v for i, v in enumerate(rng.normal(0.85, 0.03, 10))}
    b = {k: v - 0.02 + rng.normal(0, 0.01) for k, v in a.items()}
    c = stats.paired_compare(a, b)
    d = [a[k] - b[k] for k in sorted(a)]
    assert c["p_wilcoxon"] == pytest.approx(sps.wilcoxon(d).pvalue)
    assert c["mean_diff"] == pytest.approx(np.mean(d))


def test_paired_compare_needs_same_people():
    with pytest.raises(LfsegError, match="p3"):
        stats.paired_compare({"p1": 1, "p2": 1}, {"p1": 1, "p3": 1})


def test_holm():
    assert stats.holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_seed_averaging_and_preliminary_flag():
    rows = [{"person": "p1", "class": "x", "seed": s, "dice": v} for s, v in ((0, 0.8), (1, 0.9))]
    means, n, spread = stats.average_seeds(rows, "dice")
    assert means[("p1", "x")] == pytest.approx(0.85) and n == 2 and stats.preliminary(n)
    assert not stats.preliminary(3)


# --- report ---------------------------------------------------------------------------------------------------
def _rows(setup, site, people, dice, seeds=(0, 1, 2)):
    return [{"setup": setup, "seed": s, "site": site, "person": p, "class": "total", "dice": d + 0.001 * s,
             "hd95_mm": 2.0, "abs_vol_err_pct": 5.0, "miss": False}
            for p, d in zip(people, dice) for s in seeds]


def test_two_site_summary_has_per_site_and_pooled_rows():
    rows = _rows("A2", "ds006557", ["a", "b", "c"], [0.8, 0.85, 0.9]) + _rows("A2", "lumc", ["d", "e"], [0.7, 0.75])
    s = report.summarize(rows)
    assert [r["site"] for r in s] == ["ds006557", "lumc", "pooled"]
    assert s[2]["n_people"] == 5 and not s[0]["preliminary"]
    md = report.summary_markdown(s)
    assert "pooled" in md and "ds006557" in md


def test_compare_setups_holm_and_preliminary():
    people = [f"p{i}" for i in range(8)]
    base = _rows("A0", "ds", people, np.linspace(0.6, 0.7, 8))
    better = _rows("A2", "ds", people, np.linspace(0.6, 0.7, 8) + 0.1)
    same = _rows("A1", "ds", people, np.linspace(0.6, 0.7, 8) + np.array([.01, -.01] * 4))
    comps = {c["setup"]: c for c in report.compare_setups(base + better + same, "A0")}
    assert comps["A2"]["mean_diff"] == pytest.approx(0.1) and comps["A2"]["significant"] is True
    assert comps["A2"]["p_holm"] >= comps["A2"]["p_wilcoxon"]
    two_seeds = _rows("A3", "ds", people, np.linspace(0.6, 0.7, 8) + 0.1, seeds=(0, 1))
    c = report.compare_setups(base + two_seeds, "A0")[0]
    assert c["preliminary"] and c["significant"] == "not stated (preliminary)"


def test_csv_round_trip(tmp_path):
    rows = [{"setup": "A0", "seed": 0, "site": "s", "dataset": "d", "set": "v", "person": "p", "class": "c",
             "dice": None, "hd95_mm": math.inf, "ref_ml": 1.0, "pred_ml": 0.0, "vol_err_pct": -100.0,
             "abs_vol_err_pct": 100.0, "miss": True}]
    report.write_csv(rows, tmp_path / "m.csv")
    r = report.read_csv(tmp_path / "m.csv")[0]
    assert r["dice"] is None and math.isinf(r["hd95_mm"]) and r["vol_err_pct"] == -100.0


# --- run log and test lock ------------------------------------------------------------------------------------
def test_test_lock_refuses_second_run(tmp_path):
    locks = tmp_path / "locks.json"
    runlog.check_lock("chg", "ds", "test", locks)
    runlog.write_lock("chg", "ds", "test", {"run_id": "r1"}, locks)
    with pytest.raises(LfsegError, match="already evaluated once"):
        runlog.check_lock("chg", "ds", "test", locks)
    runlog.check_lock("other-change", "ds", "test", locks)


def test_log_entry_fields(tmp_path):
    e = runlog.base_entry("r1", kind="evaluate", outputs=["runs/r1/metrics.csv"])
    runlog.append_log(e, tmp_path / "log.jsonl")
    got = json.loads((tmp_path / "log.jsonl").read_text())
    for k in ("run_id", "time", "git", "registry_sha", "split_hashes", "outputs"):
        assert k in got
    assert "ds006557.json" in got["split_hashes"]
