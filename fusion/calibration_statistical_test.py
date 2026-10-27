"""Calibration of the seed-ensembled predictions before and after Platt scaling.

Predictions are averaged across seeds, as in statistical_test.py.
A Platt calibrator is fitted on the validation ensemble and applied unchanged to the test ensemble.
Reported metrics are the Brier score, scaled Brier score, calibration slope, calibration-in-the-large and ECE.
Confidence intervals use the patient-clustered bootstrap of statistical_test.py, with the same seed.
The calibrator is not refitted within the bootstrap.

Output: OUTPUT_DIR/calibration_results.csv
"""

import os
import glob
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression

from calibration import fit_calibrator, _logit


# Paths and settings
SEQ_DIR     = 'outputs_final/seq_gru/predictions'
SEQ_LLR_DIR = 'outputs_final/seq_llr_gru/predictions'
TREES_DIR   = 'outputs_final/trees/predictions'
OUTPUT_DIR  = 'outputs_final/paper_stats'
HIDDEN_SIZE = 64
N_BINS      = 10
N_BOOTSTRAP = 10000
BOOT_SEED   = 20260526


def expected_calibration_error(y_true, probs, n_bins=N_BINS):
    """Return the expected calibration error over equal-width bins (as in metrics.py)."""
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (probs >= bin_edges[i]) & (probs <= bin_edges[i + 1])
        else:
            mask = (probs >= bin_edges[i]) & (probs < bin_edges[i + 1])
        if mask.sum() == 0:
            continue
        ece += mask.sum() * abs(y_true[mask].mean() - probs[mask].mean())
    return ece / len(y_true)


def brier(y_true, probs):
    """Return the Brier score."""
    return float(np.mean((probs - y_true) ** 2))


def brier_null(y):
    """Return the Brier score of predicting the observed event rate for every patient-month."""
    ybar = y.mean()
    return float(ybar * (1.0 - ybar))


def scaled_brier(y, p):
    """Return the scaled Brier score, 1 - Brier / Brier_null."""
    return float(1.0 - brier(y, p) / brier_null(y))


def calibration_slope(y, p):
    """Return the slope of a logistic regression of the outcome on the logit of p."""
    z = _logit(p).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver='lbfgs', max_iter=1000).fit(z, y)
    return float(lr.coef_[0, 0])


def calibration_in_the_large(y, p):
    """Return the intercept of a logistic regression with the logit of p as offset."""
    z = _logit(p)
    f = lambda a: np.sum(y - 1.0 / (1.0 + np.exp(-(z + a))))
    return float(brentq(f, -10.0, 10.0))


def load_and_average(predictions_dir, prefix, split):
    """Return the mean predicted probability across seeds per patient-month, as in statistical_test.py."""
    if split == 'test':
        pattern = os.path.join(predictions_dir, f'{prefix}_seed*.csv')
        files = [f for f in glob.glob(pattern) if not f.endswith('_val.csv')]
    else:
        pattern = os.path.join(predictions_dir, f'{prefix}_seed*_val.csv')
        files = glob.glob(pattern)
    files = sorted(files)
    if not files:
        raise FileNotFoundError(f"No {split} files for '{prefix}' in {predictions_dir}")
    dfs = [pd.read_csv(f)[['patientkey', 'time_step', 'y_true', 'y_prob']] for f in files]
    avg = (pd.concat(dfs, ignore_index=True)
             .groupby(['patientkey', 'time_step'], sort=False)
             .agg(y_true=('y_true', 'first'), y_prob=('y_prob', 'mean'))
             .reset_index())
    avg = avg[avg['y_true'].isin([0, 1])].dropna(subset=['y_prob'])
    return avg.reset_index(drop=True), len(files)


def _patient_index_map(pats):
    uniq = np.unique(pats)
    return uniq, {pp: np.where(pats == pp)[0] for pp in uniq}


def bootstrap_calibration(df_test, p_cal, n_bins, n_bootstrap, seed):
    """Return point estimates and patient-clustered bootstrap CIs of the calibration metrics."""
    y = df_test['y_true'].values.astype(int)
    uniq, pat2idx = _patient_index_map(df_test['patientkey'].values)
    n_pats = len(uniq)

    point = {'brier_cal':  brier(y, p_cal),
             'sbrier_cal': scaled_brier(y, p_cal),
             'slope_cal':  calibration_slope(y, p_cal),
             'citl_cal':   calibration_in_the_large(y, p_cal),
             'ece_cal':    expected_calibration_error(y, p_cal, n_bins)}

    rng = np.random.RandomState(seed)
    B  = np.full(n_bootstrap, np.nan)
    S  = np.full(n_bootstrap, np.nan)
    SL = np.full(n_bootstrap, np.nan)
    C  = np.full(n_bootstrap, np.nan)
    E  = np.full(n_bootstrap, np.nan)

    for b in range(n_bootstrap):
        samp = uniq[rng.randint(0, n_pats, size=n_pats)]
        idx  = np.concatenate([pat2idx[pp] for pp in samp])
        yb, pb = y[idx], p_cal[idx]
        B[b] = brier(yb, pb)
        E[b] = expected_calibration_error(yb, pb, n_bins)
        if 0 < yb.sum() < len(yb):
            S[b] = scaled_brier(yb, pb)
            try:
                SL[b] = calibration_slope(yb, pb)
                C[b]  = calibration_in_the_large(yb, pb)
            except Exception:
                pass

    def ci(a):
        return float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))

    out = dict(point)
    for key, arr in (('brier_cal', B), ('sbrier_cal', S), ('slope_cal', SL),
                     ('citl_cal', C), ('ece_cal', E)):
        lo, hi = ci(arr)
        out[f'{key}_ci_low'], out[f'{key}_ci_high'] = lo, hi
    out['n_boot_failed'] = int(np.isnan(SL).sum())
    return out


def run_model(name, prefix, predictions_dir, cal_method, n_bins,
              n_bootstrap, seed):
    """Return raw and calibrated metrics of one model."""
    df_test, n_seeds = load_and_average(predictions_dir, prefix, 'test')
    y = df_test['y_true'].values.astype(int)
    p_raw = df_test['y_prob'].values.astype(np.float64)

    if cal_method == 'identity':
        p_cal = p_raw
    else:
        df_val, _ = load_and_average(predictions_dir, prefix, 'val')
        calibrator = fit_calibrator(df_val['y_prob'].values,
                                    df_val['y_true'].values.astype(int),
                                    method=cal_method)
        p_cal = calibrator(p_raw)

    row = {'model': name, 'cal_method': cal_method, 'n_seeds': n_seeds,
           'n_patients': df_test['patientkey'].nunique(),
           'n_windows': len(df_test), 'n_pos': int(y.sum()),
           'obs_rate': float(y.mean()),
           'brier_null': brier_null(y),
           'auroc_check': roc_auc_score(y, p_raw),
           'brier_raw': brier(y, p_raw),
           'sbrier_raw': scaled_brier(y, p_raw),
           'slope_raw': calibration_slope(y, p_raw),
           'citl_raw': calibration_in_the_large(y, p_raw),
           'ece_raw': expected_calibration_error(y, p_raw, n_bins)}
    row.update(bootstrap_calibration(df_test, p_cal, n_bins, n_bootstrap, seed))
    return row


def main():
    h = HIDDEN_SIZE
    # (display name, file prefix, predictions folder, calibration method)
    registry = [
        ('Late-Gated',        f'Late-Gated_h{h}',                 SEQ_DIR,     'platt'),
        ('Late-Linear',       f'Late-Linear_h{h}',                SEQ_DIR,     'platt'),
        ('D-seq',             f'D-seq_h{h}',                      SEQ_DIR,     'platt'),
        ('Concat-seq',        f'Concat-seq_h{h}',                 SEQ_DIR,     'platt'),
        ('XGBoost',           'XGBoost',                          TREES_DIR,   'platt'),
        ('LightGBM',          'LightGBM',                         TREES_DIR,   'platt'),
        ('RandomForest',      'RandomForest',                     TREES_DIR,   'platt'),
        ('Late-Gated+LLR',    f'Late-Gated_h{h}',                 SEQ_LLR_DIR, 'platt'),
        ('Late-Linear+LLR',   f'Late-Linear_h{h}',                SEQ_LLR_DIR, 'platt'),
        ('D-seq+LLR',         f'D-seq_h{h}',                      SEQ_LLR_DIR, 'platt'),
        ('Concat-seq+LLR',    f'Concat-seq_h{h}',                 SEQ_LLR_DIR, 'platt'),
    ]

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"\n  Calibration stats — Platt, "
          f"{N_BOOTSTRAP} patient-clustered resamples, {N_BINS}-bin ECE\n")

    rows = []
    for name, prefix, pdir, method in registry:
        r = run_model(name, prefix, pdir, method, N_BINS, N_BOOTSTRAP, BOOT_SEED)
        rows.append(r)
        print(f"  {name:<20} AUROC={r['auroc_check']:.4f}  "
              f"Brier {r['brier_raw']:.4f} -> {r['brier_cal']:.4f} "
              f"[{r['brier_cal_ci_low']:.4f},{r['brier_cal_ci_high']:.4f}] "
              f"(null {r['brier_null']:.4f})  "
              f"sBrier {r['sbrier_cal']:.3f}  "
              f"slope {r['slope_cal']:.3f} [{r['slope_cal_ci_low']:.3f},{r['slope_cal_ci_high']:.3f}]  "
              f"CITL {r['citl_cal']:+.3f} [{r['citl_cal_ci_low']:+.3f},{r['citl_cal_ci_high']:+.3f}]")

    cols = ['model', 'cal_method', 'n_seeds', 'n_patients', 'n_windows', 'n_pos',
            'obs_rate', 'brier_null', 'auroc_check',
            'brier_raw', 'sbrier_raw', 'slope_raw', 'citl_raw', 'ece_raw',
            'brier_cal', 'brier_cal_ci_low', 'brier_cal_ci_high',
            'sbrier_cal', 'sbrier_cal_ci_low', 'sbrier_cal_ci_high',
            'slope_cal', 'slope_cal_ci_low', 'slope_cal_ci_high',
            'citl_cal', 'citl_cal_ci_low', 'citl_cal_ci_high',
            'ece_cal', 'ece_cal_ci_low', 'ece_cal_ci_high',
            'n_boot_failed']
    out = os.path.join(OUTPUT_DIR, 'calibration_results.csv')
    pd.DataFrame(rows)[cols].to_csv(out, index=False)
    print(f"\n  Saved: {out}")
    print("  Sanity: auroc_check must match the discrimination table "
          "(e.g., Late-Gated 0.8123); calibration is monotonic.\n")


if __name__ == '__main__':
    main()