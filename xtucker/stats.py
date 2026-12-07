"""Statistics helpers: bootstrap CIs, paired tests, multiple-comparison correction."""
from __future__ import annotations

import numpy as np
from scipy import stats as st


def bootstrap_ci(x, fn=np.mean, n_boot=10000, alpha=0.05, seed=0):
    x = np.asarray(x)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    boots = np.array([fn(x[i]) for i in idx]) if fn is not np.mean else x[idx].mean(1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(fn(x)), float(lo), float(hi)


def paired_bootstrap_diff(a, b, fn=np.mean, n_boot=10000, seed=0):
    """CI of fn(a) - fn(b) under paired resampling."""
    a, b = np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    d = a[idx].mean(1) - b[idx].mean(1) if fn is np.mean else np.array([fn(a[i]) - fn(b[i]) for i in idx])
    return float(fn(a) - fn(b)), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def wilcoxon(a, b):
    """Two-sided paired Wilcoxon signed-rank test; returns (statistic, p). Zero diffs dropped."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.allclose(a, b):
        return 0.0, 1.0
    r = st.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return float(r.statistic), float(r.pvalue)


def mcnemar(a_bool, b_bool):
    """Exact McNemar test on paired binary outcomes (e.g. 'prediction flipped')."""
    a, b = np.asarray(a_bool, bool), np.asarray(b_bool, bool)
    n01, n10 = int(np.sum(~a & b)), int(np.sum(a & ~b))
    n = n01 + n10
    p = 1.0 if n == 0 else float(min(1.0, 2 * st.binom.cdf(min(n01, n10), n, 0.5)))
    return n01, n10, p


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (m - k) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()
