"""Test-set evaluation of the pathogen-specific models (Figure 8), with the procedure of statistical_test.py.

Each model is Late-Gated with 108 predictors, trained on infection with one pathogen group.
Positives are the group's patient-months; negatives are all other valid patient-months.

Procedure:
  1. Predictions are averaged across the ten seeds.
  2. On the validation set, against the evaluated label: one Platt calibrator per model, and thresholds for
     specificity >= 0.90 and sensitivity >= 0.80 (per period if THRESHOLD_SCOPE == 'period').
  3. On the test set: patient-clustered bootstrap with N_BOOTSTRAP resamples; point estimates on the full test set.

Strata: all test patient-months and five periods after transplantation.

Outputs in OUTPUT_DIR: metrics.csv and test_ensemble_<target>.csv (used by report_pathogens.py).
Run from fusion_pathogens/.
"""

import os
import glob
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.metrics import roc_curve

from calibration import fit_calibrator


# Settings
PRED_ROOT      = 'outputs_pathogens/seq_gru'  # <PRED_ROOT>/<target>/predictions
OUTPUT_DIR     = 'outputs_pathogens/eval'
PREFIX         = 'Late-Gated_h64'
N_SEEDS        = 10

GROUPS = ['enterobacterales', 'gram_positive', 'gn_nonfermenters', 'clostridium']

N_BOOTSTRAP = 10000
BOOT_SEED   = 20260526
MIN_SPEC, MIN_SENS, N_BINS = 0.90, 0.80, 10
THRESHOLD_SCOPE = 'period'  # period thresholds: 'period' or 'global'

MIN_POS          = 10  # minimum test positives in a stratum
MIN_POS_PATIENTS = 10  # minimum patients among them
MIN_VAL_POS      = 10  # minimum validation positives for a period threshold
MIN_BOOT_VALID_FRAC = 0.90  # CI only if >= 90% of replicates are finite

# (name, first day excluded, last day included). 'All' includes t = 120,
# whose outcome window is days 3601-3630.
STRATA = [('All', None, None),
          ('0-30 d', 0, 30), ('31-180 d', 30, 180), ('181-360 d', 180, 360),
          ('361-720 d', 360, 720), ('721-3600 d', 720, 3600)]


METRICS = ['AUROC', 'AUPRC', 'SENS_AT_SPEC90', 'SPEC_AT_SENS80', 'REALIZED_SENS80',
           'BRIER', 'SBRIER', 'SLOPE', 'CITL', 'ECE']
DISC = ['AUROC', 'AUPRC']
_EPS = 1e-6


# Metrics (fast versions, checked against sklearn by check_metrics)

def auc_ap(y, p):
    """Return AUROC and AUPRC; ties are handled as in sklearn."""
    n, n_pos = len(y), int(y.sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan, np.nan
    order = np.argsort(p, kind='mergesort')
    p_s, y_s = p[order], y[order]
    new = np.empty(n, dtype=bool)
    new[0] = True
    new[1:] = p_s[1:] != p_s[:-1]
    starts = np.flatnonzero(new)
    counts = np.diff(np.append(starts, n))
    rank = (starts + (counts - 1) / 2.0)[np.cumsum(new) - 1] + 1.0
    auc = (rank[y_s == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    # AUPRC: one point per distinct score, from the highest down
    tp = np.cumsum(y_s[::-1])
    k = np.arange(1, n + 1)
    last = np.append(new[::-1][:-1], True)
    prec, rec = tp[last] / k[last], tp[last] / n_pos
    ap = np.sum(prec * np.diff(np.concatenate([[0.0], rec])))
    return float(auc), float(ap)


def ece(y, p):
    """Return the 10-bin ECE, as in metrics.expected_calibration_error."""
    edges = np.linspace(0, 1, N_BINS + 1)
    b = np.clip(np.searchsorted(edges, p, side='right') - 1, 0, N_BINS - 1)
    diff = (np.bincount(b, weights=y, minlength=N_BINS)
            - np.bincount(b, weights=p, minlength=N_BINS))
    return float(np.abs(diff).sum() / len(y))


def brier(y, p):
    """Return the Brier score."""
    return float(np.mean((p - y) ** 2))


def sbrier(y, p):
    """Return the scaled Brier score."""
    null = y.mean() * (1 - y.mean())
    return float(1 - brier(y, p) / null) if null > 0 else np.nan


def _logit(p):
    """Return the logit of clipped probabilities."""
    p = np.clip(p, _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def calibration_slope(y, p, beta0=None, return_beta=False):
    """Return the calibration slope a of logit P(y=1) = a * logit(p) + b, fitted by Newton-Raphson to convergence."""
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan
    X = np.column_stack([_logit(p), np.ones(len(p))])
    beta = (np.array(beta0, float) if beta0 is not None
            else np.array([0.0, np.log(y.mean() / (1 - y.mean()))]))
    ll = lambda bt: float(np.sum(y * (X @ bt) - np.logaddexp(0, X @ bt)))
    ll_old = ll(beta)
    for _ in range(100):
        mu = 1 / (1 + np.exp(-(X @ beta)))
        H = (X * (mu * (1 - mu))[:, None]).T @ X
        try:
            step = np.linalg.solve(H, X.T @ (y - mu))
        except np.linalg.LinAlgError:
            return np.nan
        t = 1.0
        while True:  # step halving
            ll_new = ll(beta + t * step)
            if ll_new >= ll_old - 1e-12 or t < 1e-6:
                break
            t /= 2
        beta, ll_old = beta + t * step, ll_new
        if np.max(np.abs(t * step)) < 1e-10:
            break
    return beta if return_beta else float(beta[0])


def citl(y, p):
    """Return calibration-in-the-large: the intercept with the slope fixed at 1."""
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan
    z = _logit(p)
    try:
        return float(brentq(lambda a: np.sum(y - 1 / (1 + np.exp(-(z + a)))), -30, 30))
    except ValueError:
        return np.nan


def threshold_spec(y, p):
    """Return the threshold with the highest sensitivity at specificity >= MIN_SPEC."""
    fpr, tpr, thr = roc_curve(y, p)
    ok = (1 - fpr) >= MIN_SPEC
    return float(thr[ok][np.argmax(tpr[ok])] if ok.any()
                 else thr[np.argmin(np.abs(1 - fpr - MIN_SPEC))])


def threshold_sens(y, p):
    """Return the threshold with the highest specificity at sensitivity >= MIN_SENS."""
    fpr, tpr, thr = roc_curve(y, p)
    ok = tpr >= MIN_SENS
    return float(thr[ok][np.argmax((1 - fpr)[ok])] if ok.any()
                 else thr[np.argmin(np.abs(tpr - MIN_SENS))])


def sens_spec(y, p, thr):
    """Return (sensitivity, specificity) at a fixed threshold."""
    if not np.isfinite(thr):
        return np.nan, np.nan
    pred, pos = p >= thr, y == 1
    return (np.count_nonzero(pred & pos) / pos.sum(),
            np.count_nonzero(~pred & ~pos) / (~pos).sum())


def compute(y, p, pc, thr90, thr80, disc_only=False, slope0=None):
    """Return all metrics of one sample; p is raw and pc Platt-calibrated."""
    a, ap = auc_ap(y, p)
    out = {'AUROC': a, 'AUPRC': ap}
    if disc_only:
        return out
    sens80, spec80 = sens_spec(y, p, thr80)
    out.update({'SENS_AT_SPEC90': sens_spec(y, p, thr90)[0],
                'SPEC_AT_SENS80': spec80, 'REALIZED_SENS80': sens80,
                'BRIER': brier(y, pc), 'SBRIER': sbrier(y, pc),
                'SLOPE': calibration_slope(y, pc, beta0=slope0),
                'CITL': citl(y, pc), 'ECE': ece(y, pc)})
    return out


def check_metrics():
    """Check the fast metrics against sklearn and metrics.expected_calibration_error."""
    from sklearn.metrics import roc_auc_score, average_precision_score
    from sklearn.linear_model import LogisticRegression
    rng = np.random.RandomState(0)
    y = (rng.rand(5000) < 0.03).astype(int)
    p = 1 / (1 + np.exp(-(rng.randn(5000) + 2 * y - 3)))
    p[:200] = np.round(p[:200], 2)  # ties
    e_ref, edges = 0.0, np.linspace(0, 1, N_BINS + 1)
    for i in range(N_BINS):
        m = (p >= edges[i]) & ((p <= edges[i + 1]) if i == N_BINS - 1 else (p < edges[i + 1]))
        if m.sum():
            e_ref += m.sum() * abs(y[m].mean() - p[m].mean())
    lr = LogisticRegression(C=1e6, max_iter=10000, tol=1e-10).fit(_logit(p).reshape(-1, 1), y)
    a, ap = auc_ap(y, p)
    errs = {'AUROC': abs(a - roc_auc_score(y, p)),
            'AUPRC': abs(ap - average_precision_score(y, p)),
            'ECE': abs(ece(y, p) - e_ref / len(y)),
            'SLOPE': abs(calibration_slope(y, p) - lr.coef_[0, 0])}
    if max(errs.values()) > 1e-4:
        raise AssertionError(f"Metric mismatch: {errs}")
    print("  Metric check passed: " + ", ".join(f"{k} {v:.0e}" for k, v in errs.items()))


# Loading

def load_ensemble(pdir, split):
    """Return the mean predicted probability across seeds per patient-month."""
    files = sorted(glob.glob(os.path.join(pdir, f'{PREFIX}_seed*_val.csv'))) if split == 'val' \
        else sorted(f for f in glob.glob(os.path.join(pdir, f'{PREFIX}_seed*.csv'))
                    if not f.endswith('_val.csv'))
    if len(files) != N_SEEDS:
        raise ValueError(f"{pdir} ({split}): found {len(files)} seed files, expected {N_SEEDS}")
    df = (pd.concat([pd.read_csv(f)[['patientkey', 'time_step', 'y_true', 'y_prob']]
                     for f in files])
          .groupby(['patientkey', 'time_step'], sort=False)
          .agg(y_true=('y_true', 'first'), y_prob=('y_prob', 'mean')).reset_index())
    return df[df['y_true'].isin([0, 1])]


def build_frame(target, split):
    """Return one row per patient-month with the group label y and the ensemble probability p_<target>."""
    keys = ['patientkey', 'time_step']
    grp = load_ensemble(os.path.join(PRED_ROOT, target, 'predictions'), split)
    df = grp.rename(columns={'y_true': 'y', 'y_prob': f'p_{target}'})
    return df.sort_values(keys).reset_index(drop=True)


# Bootstrap

def bootstrap(y, arrays, thr, pats, disc_only):
    """Return point estimates and bootstrap draws; all models share the resampled patients.

    arrays maps a model to (raw, calibrated) probabilities; thr maps a model to (thr90, thr80).
    """
    names = DISC if disc_only else METRICS
    uniq = np.unique(pats)
    rows_of = [np.flatnonzero(pats == u) for u in uniq]
    point = {m: compute(y, p, pc, *thr[m], disc_only) for m, (p, pc) in arrays.items()}
    warm = {m: None if disc_only else calibration_slope(y, pc, return_beta=True)
            for m, (p, pc) in arrays.items()}
    draws = {m: {k: np.full(N_BOOTSTRAP, np.nan) for k in names} for m in arrays}

    rng = np.random.RandomState(BOOT_SEED)
    for b in range(N_BOOTSTRAP):
        idx = np.concatenate([rows_of[i] for i in rng.randint(0, len(uniq), len(uniq))])
        yb = y[idx]
        if 0 < yb.sum() < len(yb):
            for m, (p, pc) in arrays.items():
                r = compute(yb, p[idx], pc[idx], *thr[m], disc_only, warm[m])
                for k in names:
                    draws[m][k][b] = r[k]
    return point, draws


def ci(arr):
    """Return the 95% percentile interval, or NaN if too few replicates are finite."""
    arr = arr[np.isfinite(arr)]
    if len(arr) < MIN_BOOT_VALID_FRAC * N_BOOTSTRAP:
        return np.nan, np.nan
    return tuple(float(v) for v in np.percentile(arr, [2.5, 97.5]))


def period_to_timesteps(lo, hi):
    """Return the first and last time step of the period (lo, hi] in days."""
    assert lo % 30 == 0 and hi % 30 == 0
    return lo // 30, hi // 30 - 1


# Main

def evaluate(target):
    """Evaluate the model of one pathogen group and return the metric rows."""
    val, test = build_frame(target, 'val'), build_frame(target, 'test')
    test.to_csv(os.path.join(OUTPUT_DIR, f'test_ensemble_{target}.csv'), index=False)
    models = [target]
    yv, yt = val['y'].values.astype(int), test['y'].values.astype(int)

    # Fitted on validation against this target's label, then fixed
    cal = {m: fit_calibrator(val[f'p_{m}'].values, yv, method='platt') for m in models}
    thr_all = {m: (threshold_spec(yv, val[f'p_{m}'].values),
                   threshold_sens(yv, val[f'p_{m}'].values)) for m in models}

    print(f"\n{'#' * 78}\n  {target}: test {len(test)} months, {yt.sum()} positives | "
          f"val {len(val)} months, {yv.sum()} positives\n{'#' * 78}")

    strata = list(STRATA)
    rows = []
    for name, lo, hi in strata:
        if lo is None:
            mt, mv = np.ones(len(test), bool), np.ones(len(val), bool)
        else:
            t0, t1 = period_to_timesteps(lo, hi)
            mt = test['time_step'].between(t0, t1).values
            mv = val['time_step'].between(t0, t1).values
        sub, y = test[mt], yt[mt]
        n_pos, n_pos_pat = int(y.sum()), sub.loc[y == 1, 'patientkey'].nunique()
        if n_pos < MIN_POS or n_pos_pat < MIN_POS_PATIENTS or n_pos == len(y):
            print(f"  {name:<16} skipped: {n_pos} positives from {n_pos_pat} patients")
            continue

        arrays, thr = {}, {}
        for m in models:
            p = sub[f'p_{m}'].values
            arrays[m] = (p, cal[m](p))
            if lo is None or THRESHOLD_SCOPE == 'global':
                thr[m] = thr_all[m]
            else:
                yvp, pvp = yv[mv], val.loc[mv, f'p_{m}'].values
                thr[m] = ((threshold_spec(yvp, pvp), threshold_sens(yvp, pvp))
                          if MIN_VAL_POS <= yvp.sum() < len(yvp) else (np.nan, np.nan))

        point, draws = bootstrap(y, arrays, thr, sub['patientkey'].values, False)

        info = {'target': target, 'stratum': name, 'day_from': lo, 'day_to': hi,
                'n_obs': len(y), 'n_pos': n_pos, 'n_pos_patients': n_pos_pat,
                'n_patients': sub['patientkey'].nunique(), 'prevalence': n_pos / len(y)}
        for m in models:
            m_info = {**info, 'model': m, 'thr_spec90': thr[m][0], 'thr_sens80': thr[m][1]}
            for k in draws[m]:
                lo_ci, hi_ci = ci(draws[m][k])
                rows.append({**m_info, 'metric': k, 'value': point[m][k],
                             'ci_lo': lo_ci, 'ci_hi': hi_ci})
            p = arrays[m][0]
            for k, v in {'BRIER_RAW': brier(y, p), 'SBRIER_RAW': sbrier(y, p),
                         'SLOPE_RAW': calibration_slope(y, p), 'CITL_RAW': citl(y, p),
                         'ECE_RAW': ece(y, p)}.items():
                rows.append({**m_info, 'metric': k, 'value': v,
                             'ci_lo': np.nan, 'ci_hi': np.nan})
            line = f"  {name:<16} {m:<17} AUROC {point[m]['AUROC']:.3f}  AUPRC {point[m]['AUPRC']:.3f}"
            line += (f"  Spec@Sens80 {point[m]['SPEC_AT_SENS80']:.3f} "
                     f"(sens {point[m]['REALIZED_SENS80']:.3f})  slope {point[m]['SLOPE']:.2f}")
            print(line)

    return rows


def main():
    """Evaluate every target and save the results."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    check_metrics()
    print(f"  {N_BOOTSTRAP} patient-clustered resamples, seed {BOOT_SEED}, "
          f"period thresholds: {THRESHOLD_SCOPE}")
    rows = []
    for target in GROUPS:
        rows += evaluate(target)
        pd.DataFrame(rows).to_csv(os.path.join(OUTPUT_DIR, 'metrics.csv'), index=False)
    print(f"\n  Saved {OUTPUT_DIR}/metrics.csv\n")


if __name__ == '__main__':
    main()