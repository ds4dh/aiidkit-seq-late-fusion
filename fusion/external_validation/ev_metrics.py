"""Metrics shared by the external validation steps."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


def fit_logistic(z, y, offset=None, slope=True):
    """Unpenalized logistic fit of y on z by damped Newton.
    slope=True : logit P = a + b*z            returns (a, b)
    slope=False: logit P = a + z (z as offset) returns (a, 1.0)"""
    y = np.asarray(y, dtype=float)
    X = np.column_stack([np.ones_like(z), z]) if slope else np.ones((len(z), 1))
    off = 0.0 if slope else z

    def nll(b):
        eta = X @ b + off
        return float(np.sum(np.logaddexp(0, eta) - y * eta))

    beta = np.array([0.0, 1.0]) if slope else np.array([0.0])
    f = nll(beta)
    for _ in range(100):
        q = sigmoid(X @ beta + off)
        H = X.T @ (X * (q * (1 - q))[:, None]) + 1e-9 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - q))
        t = 1.0
        while t > 1e-6 and nll(beta + t * step) > f:
            t /= 2
        beta = beta + t * step
        f_new = nll(beta)
        if abs(f - f_new) < 1e-10:
            break
        f = f_new
    return (float(beta[0]), float(beta[1])) if slope else (float(beta[0]), 1.0)


def calibration_slope(y, p):
    return fit_logistic(logit(p), y, slope=True)[1]


def calibration_in_the_large(y, p):
    return fit_logistic(logit(p), y, slope=False)[0]


def sens_spec(y, pred):
    y = np.asarray(y)
    pred = np.asarray(pred, dtype=bool)
    tp, fn = (pred & (y == 1)).sum(), (~pred & (y == 1)).sum()
    tn, fp = (~pred & (y == 0)).sum(), (pred & (y == 0)).sum()
    return tp / max(tp + fn, 1), tn / max(tn + fp, 1)


def point_metrics(y, p, thr=None, pred=None):
    """Discrimination + calibration; sens/spec from a threshold or from given binary predictions."""
    y = np.asarray(y)
    if pred is None and thr is not None:
        pred = p >= thr
    out = {'AUROC': roc_auc_score(y, p), 'AUPRC': average_precision_score(y, p),
           'brier': brier_score_loss(y, p), 'cal_slope': calibration_slope(y, p),
           'cal_in_the_large': calibration_in_the_large(y, p), 'O_E': y.mean() / np.mean(p)}
    if pred is not None:
        out['sensitivity'], out['specificity'] = sens_spec(y, pred)
    return out


def cluster_bootstrap(df, fn, n_boot=1000, seed=20261116, group='patientkey'):
    """Patient-clustered bootstrap. fn(sub_df) -> dict of metrics. Returns {k: (lo, hi)}."""
    rng = np.random.default_rng(seed)
    g = df.groupby(group).indices
    keys = np.array(list(g))
    res = {}
    for _ in range(n_boot):
        idx = np.concatenate([g[k] for k in rng.choice(keys, len(keys))])
        sub = df.iloc[idx]
        if sub['y_true'].nunique() < 2:
            continue
        for k, v in fn(sub).items():
            res.setdefault(k, []).append(v)
    return {k: (np.percentile(v, 2.5), np.percentile(v, 97.5)) for k, v in res.items()}


def _auc_prep(y, p, g):
    """Fixed ordering of the scores, so that a weighted AUROC costs O(n) per resample."""
    pos = y == 1
    order = np.argsort(p[~pos], kind='mergesort')
    pn = p[~pos][order]
    lo = np.searchsorted(pn, p[pos], 'left')
    hi = np.searchsorted(pn, p[pos], 'right')
    return g[~pos][order], g[pos], lo, hi


def _auc_weighted(prep, c):
    """Mann-Whitney AUROC where every row of patient k has weight c[k]."""
    gn, gp, lo, hi = prep
    wp = c[gp]
    cw = np.concatenate([[0.0], np.cumsum(c[gn])])
    den = wp.sum() * cw[-1]
    return np.nan if den == 0 else ((cw[lo] + 0.5 * (cw[hi] - cw[lo])) * wp).sum() / den


def _resample_weights(n_groups, n_boot, seed):
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups).astype(float)


def auc_ci(y, p, groups, n_boot=1000, seed=20261116):
    """AUROC with a patient-clustered bootstrap 95% CI, fast enough for many strata.
    Each resample draws patients with replacement; a patient drawn k times counts k times."""
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    g = pd.factorize(pd.Series(groups))[0]
    prep = _auc_prep(y, p, g)
    res = [_auc_weighted(prep, c) for c in _resample_weights(g.max() + 1, n_boot, seed)]
    res = np.array(res)[~np.isnan(res)]
    return roc_auc_score(y, p), float(np.percentile(res, 2.5)), float(np.percentile(res, 97.5))


def auc_diff_ci(y, p_a, p_b, groups, n_boot=1000, seed=20261116):
    """Paired AUROC difference (a - b) on the same rows, with a patient-clustered bootstrap
    95% CI (both models scored on the same resampled patients).
    Returns auc_a, auc_b, diff, lo, hi."""
    y = np.asarray(y).astype(int)
    p_a, p_b = np.asarray(p_a, dtype=float), np.asarray(p_b, dtype=float)
    g = pd.factorize(pd.Series(groups))[0]
    pa, pb = _auc_prep(y, p_a, g), _auc_prep(y, p_b, g)
    d = np.array([_auc_weighted(pa, c) - _auc_weighted(pb, c)
                  for c in _resample_weights(g.max() + 1, n_boot, seed)])
    d = d[~np.isnan(d)]
    a, b = roc_auc_score(y, p_a), roc_auc_score(y, p_b)
    return a, b, a - b, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))