"""Summaries per site (and pooled, only beside per-site rows) and paired comparisons (spec: segmentation-evaluation)."""
import csv
import math

from . import stats

FIELDS = ["setup", "seed", "site", "dataset", "set", "person", "class", "dice", "hd95_mm", "ref_ml", "pred_ml",
          "vol_err_pct", "abs_vol_err_pct", "miss"]


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("NA" if r.get(k) is None else ("inf" if isinstance(r.get(k), float) and math.isinf(r[k]) else r.get(k))) for k in FIELDS})


def read_csv(path):
    out = []
    with open(path) as f:
        for r in csv.DictReader(f):
            for k in ("dice", "hd95_mm", "ref_ml", "pred_ml", "vol_err_pct", "abs_vol_err_pct"):
                v = r.get(k)
                r[k] = None if v in (None, "", "NA") else float(v)
            out.append(r)
    return out


def _fmt(t, nd=3):
    v, lo, hi = t
    if v is None:
        return "NA"
    if math.isinf(v):
        return "inf"
    return f"{v:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def summarize(rows, seed=0):
    """Per setup x site x class (+ pooled over sites when > 1 site): mean Dice, mean HD95, median |volume error|,
    each with bootstrap CI over people, seeds averaged per person first."""
    out = []
    for setup in sorted({r["setup"] for r in rows}):
        sr = [r for r in rows if r["setup"] == setup]
        sites = sorted({r["site"] for r in sr})
        groups = [(s, [r for r in sr if r["site"] == s]) for s in sites]
        if len(sites) > 1:
            groups.append(("pooled", sr))
        for site, gr in groups:
            classes = list(dict.fromkeys(r["class"] for r in gr))
            for c in classes:
                cr = [r for r in gr if r["class"] == c]
                res = {}
                n_seeds = 0
                for m in ("dice", "hd95_mm", "abs_vol_err_pct"):
                    means, n_seeds_m, spread = stats.average_seeds(
                        [dict(r, person=f"{r['site']}/{r['person']}") for r in cr], m)
                    n_seeds = max(n_seeds, n_seeds_m)
                    vals = [v for v in means.values() if not math.isinf(v)]
                    st = stats.np.median if m == "abs_vol_err_pct" else stats.np.mean
                    res[m] = stats.bootstrap_ci(vals, stat=st, seed=seed)
                    if m == "dice":
                        res["seed_sd"] = spread.get(c)
                        res["n"] = len(means)
                misses = sum(1 for r in cr if str(r.get("miss")) in ("True", "true", "1"))
                out.append({"setup": setup, "site": site, "class": c, "n_people": res["n"], "n_seeds": n_seeds,
                            "preliminary": stats.preliminary(n_seeds), "dice": res["dice"],
                            "hd95_mm": res["hd95_mm"], "median_abs_vol_err_pct": res["abs_vol_err_pct"],
                            "seed_sd_dice": res["seed_sd"], "misses": misses})
    return out


def summary_markdown(summary):
    lines = ["| Setup | Site | Class | People | Seeds | Dice mean [95 % CI] | HD95 mm mean [CI] | "
             "Median abs. volume error % [CI] | Misses |", "|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        flag = " (preliminary: < 3 seeds)" if s["preliminary"] else ""
        lines.append(f"| {s['setup']}{flag} | {s['site']} | {s['class']} | {s['n_people']} | {s['n_seeds']} | "
                     f"{_fmt(s['dice'])} | {_fmt(s['hd95_mm'], 2)} | {_fmt(s['median_abs_vol_err_pct'], 1)} | "
                     f"{s['misses']} |")
    return "\n".join(lines) + "\n"


def compare_setups(rows, baseline, metric="dice", cls=None, seed=0):
    """Each setup vs baseline on per-person metric (seeds averaged), per site; Holm across setups within a site."""
    out = []
    sites = sorted({r["site"] for r in rows})
    for site in sites:
        sr = [r for r in rows if r["site"] == site and (cls is None or r["class"] == cls)]
        setups = sorted({r["setup"] for r in sr} - {baseline})
        base_means, base_seeds, _ = stats.average_seeds([r for r in sr if r["setup"] == baseline], metric)
        res = []
        for s in setups:
            means, n_seeds, _ = stats.average_seeds([r for r in sr if r["setup"] == s], metric)
            c = stats.paired_compare({k: v for k, v in means.items()}, {k: v for k, v in base_means.items()}, seed)
            c.update({"site": site, "setup": s, "baseline": baseline, "metric": metric, "class": cls,
                      "preliminary": stats.preliminary(min(n_seeds, base_seeds))})
            res.append(c)
        for c, adj in zip(res, stats.holm([c["p_wilcoxon"] for c in res])):
            c["p_holm"] = adj
            if c["preliminary"]:
                c["significant"] = "not stated (preliminary)"
            else:
                c["significant"] = adj < 0.05
        out += res
    return out


def comparison_markdown(comps):
    lines = ["| Site | Setup vs baseline | Metric | People | Mean paired diff [95 % CI] | Wilcoxon p | Holm p | "
             "Significant |", "|---|---|---|---|---|---|---|---|"]
    for c in comps:
        lines.append(f"| {c['site']} | {c['setup']} vs {c['baseline']} | {c['metric']}"
                     f"{' (' + c['class'] + ')' if c['class'] else ''} | {c['n']} | "
                     f"{_fmt((c['mean_diff'], c['ci_low'], c['ci_high']))} | {c['p_wilcoxon']:.4g} | "
                     f"{c['p_holm']:.4g} | {c['significant']} |")
    return "\n".join(lines) + "\n"
