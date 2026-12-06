"""Uncertainty and comparisons over people (spec: segmentation-evaluation).

People are the independent unit: bootstrap resamples people; comparisons pair people; seeds are averaged per
person first.
"""
import math

import numpy as np
from scipy import stats

from .. import LfsegError

N_BOOT = 10_000
MIN_SEEDS = 3


def bootstrap_ci(values, stat=np.mean, n=N_BOOT, seed=0, level=0.95):
    x = np.asarray([v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))], float)
    if len(x) == 0:
        return (None, None, None)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    boots = stat(x[idx], axis=1)
    lo, hi = np.percentile(boots, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return (float(stat(x)), float(lo), float(hi))


def paired_compare(a, b, seed=0):
    """a, b: {person: value} for two setups. Same people required."""
    if set(a) != set(b):
        raise LfsegError("setups were scored on different people; unmatched: "
                         + ", ".join(sorted(set(a) ^ set(b))))
    people = sorted(a)
    d = np.array([a[p] - b[p] for p in people], float)
    mean, lo, hi = bootstrap_ci(d, seed=seed)
    if len(d) == 0 or np.all(d == 0):
        p = 1.0
    else:
        p = float(stats.wilcoxon(d, alternative="two-sided").pvalue)
    return {"n": len(people), "mean_diff": mean, "ci_low": lo, "ci_high": hi, "p_wilcoxon": p}


def holm(pvalues):
    """Holm step-down adjusted p-values, same order as input."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adj, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvalues[i])
        adj[i] = min(1.0, running)
    return adj


def average_seeds(rows, metric):
    """rows: dicts with person, class, seed, metric. Returns ({(person, class): mean over seeds}, n_seeds, seed spread).

    seed spread = SD across seeds of the per-seed mean over people (per class)."""
    by, per_seed = {}, {}
    seeds = set()
    for r in rows:
        v = r.get(metric)
        if v is None or v == "" or (isinstance(v, float) and math.isnan(v)):
            continue
        v = float(v)
        seeds.add(r["seed"])
        by.setdefault((r["person"], r["class"]), []).append(v)
        per_seed.setdefault((r["class"], r["seed"]), []).append(v)
    means = {k: float(np.mean(v)) for k, v in by.items()}
    spread = {}
    for c in {k[0] for k in per_seed}:
        ms = [np.mean(v) for (cc, _), v in per_seed.items() if cc == c]
        spread[c] = float(np.std(ms, ddof=1)) if len(ms) > 1 else None
    return means, len(seeds), spread


def preliminary(n_seeds):
    return n_seeds < MIN_SEEDS
