"""Step 07: Late-Gated with all predictors, trained on the STCS, applied without retraining to HCFMB and to the STCS test set.

Predictors not collected in HCFMB keep the values of the STCS cleaning rules, and predictions are averaged
over the six Swiss transplant centers. Platt scaling and threshold come from the STCS validation set.
"""

import argparse
import glob

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

from ev_config import out_dir, FUSION_DIR, PRED_07
from crosswalk import CROSSWALK
from brazil_io import patients

from fusion_config import TRAIN_CSV, TEST_CSV, SEEDS, TARGET_COL
from data import load_sequences
from models import LateGated
from io_utils import load_model, load_meta
from calibration import fit_calibrator
from metrics import find_threshold_at_sensitivity

OUT = out_dir('07_all_predictors_model')
BRAZIL_CSV = out_dir('04_cleaned') / 'brazil_cleaned.csv'

CONFIG_NAME, ARCH, HIDDEN = 'Late-Gated', 'gru', 64
CKPT_DIR = FUSION_DIR / 'outputs_final' / 'seq_gru'
CENTER = 'Procedure provider'
N_CENTERS = 6
MIN_SENS = 0.80
PERIODS = [(0, 1, 'month 1'), (2, 6, 'months 2-6'), (7, 12, 'months 7-12'),
           (13, 24, 'year 2'), (25, 999, 'years 3-10')]   # by predicted month n+1
BATCH = 256
BOOT_SEED = 20261116


# Models and inputs

def load_models(n_dyn, n_stat):
    models = []
    for s in SEEDS:
        base = CKPT_DIR / 'saved_models' / f'{CONFIG_NAME}_h{HIDDEN}_seed{s}'
        meta = load_meta(str(base) + '.json')
        assert not meta.get('use_llr', False) and meta['n_dynamic'] == n_dyn and meta['n_static'] == n_stat, meta
        m = LateGated(n_dyn, n_stat, hidden_size=meta['hidden_size'], arch=meta['arch'])
        models.append(load_model(m, str(base) + '.pt').eval())
    return models


@torch.no_grad()
def ensemble_probs(models, Xd, Xs):
    """Mean of the seed probabilities, shape (N, T)."""
    out = np.zeros(Xd.shape[:2], dtype=np.float64)
    for m in models:
        for i in range(0, Xd.shape[0], BATCH):
            out[i:i + BATCH] += torch.sigmoid(m(Xd[i:i + BATCH], Xs[i:i + BATCH])).numpy()
    return out / len(models)


def select(d, keys):
    """Keep the patients in `keys` (None = all). Tensors are per patient, first axis."""
    Xs, Xd, Y, pks, tss = d
    if keys is None:
        return d
    idx = [i for i, p in enumerate(pks) if p[0] in keys]
    assert len(idx) == len(keys), f'{len(keys) - len(idx)} selected patients not found in the data'
    return Xs[idx], Xd[idx], Y[idx], [pks[i] for i in idx], [tss[i] for i in idx]


def absent_indices(static_feat, dynamic_feat):
    s = [i for i, f in enumerate(static_feat) if CROSSWALK[f]['status'] == 'absent']
    d = [j for j, f in enumerate(dynamic_feat) if CROSSWALK[f]['status'] == 'absent']
    return s, d


def missing_rule_values(d, s_idx, d_idx):
    """Model-input values of the absent predictors in HCFMB, where step 04 set them by the STCS
    cleaning rules. They must be one value per predictor (static) and per month (longitudinal)."""
    Xs, Xd, _, _, tss = d
    vs = Xs[:, s_idx]
    assert torch.allclose(vs, vs[:1].expand_as(vs), atol=1e-5), 'absent static values differ between patients'
    ts = np.asarray(tss, dtype=np.int64)
    real = ts >= 0
    vals, m = Xd.numpy()[real][:, d_idx], ts[real]
    table = np.full((m.max() + 1, len(d_idx)), np.nan, dtype=np.float32)
    for t in np.unique(m):
        v = vals[m == t]
        assert np.allclose(v, v[:1], atol=1e-5), f'absent longitudinal values differ between patients at month {t}'
        table[t] = v[0]
    assert not np.isnan(table).any(), 'a month without HCFMB data'
    return vs[0].clone(), torch.tensor(table)


def set_missing(Xs, Xd, tss, s_idx, d_idx, vs, table):
    """A0: absent predictors of STCS patients set to the 'missing' values (same month)."""
    Xs, Xd = Xs.clone(), Xd.clone()
    Xs[:, s_idx] = vs
    m = torch.as_tensor(np.clip(np.asarray(tss, dtype=np.int64), 0, table.shape[0] - 1))   # padding: label -1
    Xd[:, :, d_idx] = table[m]
    return Xs, Xd


def predict(models, Xd, Xs, average_center, center_idx, cat_scaler):
    """Seed ensemble; if average_center, the mean over the six Swiss center codes."""
    if not average_center:
        return ensemble_probs(models, Xd, Xs)
    p = 0
    for code in range(N_CENTERS):
        Xc = Xs.clone()
        Xc[:, center_idx] = code * cat_scaler.scale_[center_idx] + cat_scaler.min_[center_idx]
        p = p + ensemble_probs(models, Xd, Xc)
    return p / N_CENTERS


def flatten(P, Y, pks, tss):
    Y = Y.numpy()
    valid = (Y == 0) | (Y == 1)
    return pd.DataFrame({'patientkey': np.asarray(pks, dtype=object)[valid],
                         'time_step': np.asarray(tss)[valid].astype(int),
                         'y_true': Y[valid].astype(int), 'p_raw': P[valid]})


# Calibration and threshold from the STCS validation set (frozen)

def load_saved(split):
    pat = f'{CONFIG_NAME}_h{HIDDEN}_seed*' + ('_val.csv' if split == 'val' else '.csv')
    files = [f for f in glob.glob(str(CKPT_DIR / 'predictions' / pat)) if split == 'val' or not f.endswith('_val.csv')]
    assert len(files) == len(SEEDS), files
    df = pd.concat([pd.read_csv(f) for f in files])
    return df.groupby(['patientkey', 'time_step'], as_index=False).agg(y_true=('y_true', 'first'), y_prob=('y_prob', 'mean'))


def frozen_calibration():
    val = load_saved('val')
    cal = fit_calibrator(val['y_prob'].values, val['y_true'].values, method='platt')
    thr = find_threshold_at_sensitivity(val['y_true'].values, cal(val['y_prob'].values), MIN_SENS)
    return cal, thr


# Metrics

def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibration_slope(y, p):
    """Slope b of logit P(y=1) = a + b*logit(p), unpenalized, fitted by Newton-Raphson
    (fast enough to run inside the bootstrap)."""
    z = _logit(p)
    X = np.column_stack([np.ones_like(z), z])

    def nll(b):
        eta = X @ b
        return float(np.sum(np.logaddexp(0, eta) - y * eta))

    beta = np.array([0.0, 1.0])
    f = nll(beta)
    for _ in range(100):                          # damped Newton with step halving
        q = 1 / (1 + np.exp(-np.clip(X @ beta, -35, 35)))
        H = X.T @ (X * (q * (1 - q))[:, None]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(H, X.T @ (y - q))
        t = 1.0
        while t > 1e-6 and nll(beta + t * step) > f:
            t /= 2
        beta, f_new = beta + t * step, nll(beta + t * step)
        if abs(f - f_new) < 1e-10:
            break
        f = f_new
    return float(beta[1])


def calibration_in_the_large(y, p):
    """Intercept a with the model logit as offset: mean(sigmoid(a + logit p)) = mean(y)."""
    z, target = _logit(p), y.mean()
    lo, hi = -20.0, 20.0                          # mean(sigmoid(a + z)) is increasing in a
    for _ in range(100):
        a = (lo + hi) / 2
        if (1 / (1 + np.exp(-np.clip(a + z, -35, 35)))).mean() < target:
            lo = a
        else:
            hi = a
    return float((lo + hi) / 2)


def point_metrics(y, p, thr):
    pred = p >= thr
    tp, fn = int((pred & (y == 1)).sum()), int((~pred & (y == 1)).sum())
    tn, fp = int((~pred & (y == 0)).sum()), int((pred & (y == 0)).sum())
    return {'AUROC': roc_auc_score(y, p), 'AUPRC': average_precision_score(y, p),
            'sensitivity': tp / max(tp + fn, 1), 'specificity': tn / max(tn + fp, 1),
            'brier': brier_score_loss(y, p), 'cal_slope': calibration_slope(y, p),
            'cal_in_the_large': calibration_in_the_large(y, p), 'O_E': y.mean() / p.mean()}


def bootstrap(df, thr, n_boot, keys=('AUROC', 'AUPRC', 'sensitivity', 'specificity', 'cal_slope', 'cal_in_the_large')):
    rng = np.random.default_rng(BOOT_SEED)
    groups = df.groupby('patientkey').indices
    pts = np.array(list(groups))
    y, p = df['y_true'].values, df['p_cal'].values
    res = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = np.concatenate([groups[k] for k in rng.choice(pts, len(pts), replace=True)])
        yb, pb = y[idx], p[idx]
        if yb.min() == yb.max():
            continue
        m = point_metrics(yb, pb, thr) if 'cal_slope' in keys else None
        for k in keys:
            res[k].append(m[k])
    return {k: (np.percentile(v, 2.5), np.percentile(v, 97.5)) for k, v in res.items()}


def summarize(name, df, thr, n_boot):
    y, p = df['y_true'].values, df['p_cal'].values
    m = point_metrics(y, p, thr)
    ci = bootstrap(df, thr, n_boot)
    row = {'scenario': name, 'patients': df['patientkey'].nunique(), 'patient_months': len(df),
           'events': int(y.sum()), 'event_rate': y.mean(), 'mean_predicted': p.mean()}
    for k, v in m.items():
        row[k] = v
        if k in ci:
            row[f'{k}_lo'], row[f'{k}_hi'] = ci[k]
    return row


def by_period(name, df, thr):
    rows = []
    month = df['time_step'] + 1
    for lo, hi, label in PERIODS:
        sub = df[(month >= lo) & (month <= hi)]
        if sub['y_true'].nunique() < 2:
            continue
        m = point_metrics(sub['y_true'].values, sub['p_cal'].values, thr)
        rows.append({'scenario': name, 'period': label, 'patient_months': len(sub),
                     'events': int(sub['y_true'].sum()), 'AUROC': m['AUROC'], 'AUPRC': m['AUPRC'],
                     'sensitivity': m['sensitivity'], 'specificity': m['specificity'],
                     'event_rate': sub['y_true'].mean(), 'mean_predicted': sub['p_cal'].mean()})
    return rows



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fast', action='store_true')
    n_boot = 100 if ap.parse_args().fast else 1000

    print('Loading STCS train (scalers) ...')
    _, Xd_tr, _, _, scaler, static_feat, dynamic_feat, _, _ = load_sequences(TRAIN_CSV)
    max_len = Xd_tr.shape[1]
    del Xd_tr
    s_idx, d_idx = absent_indices(static_feat, dynamic_feat)
    center_idx = static_feat.index(CENTER)
    assert center_idx in s_idx
    s_keep = [i for i in s_idx if i != center_idx]          # center is averaged instead
    models = load_models(len(dynamic_feat), len(static_feat))
    cal, thr = frozen_calibration()
    print(f'  {len(s_idx)} static + {len(d_idx)} longitudinal inputs absent in HCFMB; '
          f'Platt {cal.params}; threshold {thr:.4f}')

    data = {}
    for src, path in [('STCS test', TEST_CSV), ('HCFMB', str(BRAZIL_CSV))]:
        Xs, Xd, Y, _, _, sf, df_, pks, tss = load_sequences(path, scaler=scaler, max_len=max_len)
        assert sf == static_feat and df_ == dynamic_feat
        data[src] = (Xs, Xd, Y, pks, tss)

    vs, table = missing_rule_values(data['HCFMB'], s_keep, d_idx)
    test, dev = patients('test'), patients('development')
    groups = {'all': None, 'test': test, 'cohort': test | dev}

    scenarios = [  # tag, name, source, patients, set absent inputs to 'missing'?, average the center?
        ('STCS_all_predictors', 'STCS test - all predictors', 'STCS test', 'all', False, False),
        ('A0_absent_missing', 'A0 STCS test - absent predictors missing', 'STCS test', 'all', True, True),
        ('A1_test', 'A1 HCFMB test (PRIMARY)', 'HCFMB', 'test', False, True),
        ('A1_cohort', 'A1 HCFMB cohort (test + development)', 'HCFMB', 'cohort', False, True),
    ]
    for key, tag in PRED_07.items():
        assert any(f'predictions_{s[0]}.csv' == tag for s in scenarios), (key, tag)

    rows, prow = [], []
    for tag, name, src, group, missing, average_center in scenarios:
        print(f'\n== {name}')
        Xs, Xd, Y, pks, tss = select(data[src], groups[group])
        if missing:
            Xs, Xd = set_missing(Xs, Xd, tss, s_keep, d_idx, vs, table)
        P = predict(models, Xd, Xs, average_center, center_idx, scaler[1])
        df = flatten(P, Y, pks, tss)
        df['p_cal'] = cal(df['p_raw'].values)

        if name == 'STCS test - all predictors':        # reproducibility check
            saved = load_saved('test').merge(df, on=['patientkey', 'time_step'])
            diff = float((saved['y_prob'] - saved['p_raw']).abs().max())
            print(f'  max |recomputed - saved test prediction| = {diff:.2e} over {len(saved)} rows')
            assert len(saved) == len(df) and diff < 1e-4, 'could not reproduce the saved test predictions'

        df.to_csv(OUT / f'predictions_{tag}.csv', index=False)
        r = summarize(name, df, thr, n_boot)
        r['file_tag'] = tag
        rows.append(r)
        prow += by_period(name, df, thr)
        print(f"  AUROC {r['AUROC']:.3f} [{r['AUROC_lo']:.3f}-{r['AUROC_hi']:.3f}]  "
              f"sens {r['sensitivity']:.3f}  spec {r['specificity']:.3f}  "
              f"slope {r['cal_slope']:.2f}  CITL {r['cal_in_the_large']:.2f}  O/E {r['O_E']:.2f}")

    met = pd.DataFrame(rows)
    per = pd.DataFrame(prow)
    met.to_csv(OUT / 'metrics.csv', index=False)
    per.to_csv(OUT / 'metrics_by_period.csv', index=False)

    def ci(r, k, f='{:.3f}'):
        return f"{f.format(r[k])} [{f.format(r[k + '_lo'])}-{f.format(r[k + '_hi'])}]"

    tbl = pd.DataFrame([{
        'scenario': r['scenario'], 'patients': r['patients'], 'patient-months': r['patient_months'],
        'events (%)': f"{r['events']} ({100 * r['event_rate']:.2f}%)", 'AUROC': ci(r, 'AUROC'), 'AUPRC': ci(r, 'AUPRC'),
        'sens @ STCS thr': ci(r, 'sensitivity'), 'spec @ STCS thr': ci(r, 'specificity'),
        'cal. slope': ci(r, 'cal_slope', '{:.2f}'), 'CITL': ci(r, 'cal_in_the_large', '{:.2f}'),
        'O/E': f"{r['O_E']:.2f}"} for _, r in met.iterrows()])
    piv = per.pivot(index='period', columns='scenario', values='AUROC').reindex([p[2] for p in PERIODS])
    piv = piv[[s[1] for s in scenarios]]
    piv.columns = [t for t, *_ in scenarios]
    with open(OUT / 'report.md', 'w') as fh:
        fh.write('# Step 07 — original Late-Gated (GRU, h64, 10 seeds) on STCS test and HCFMB\n\n')
        fh.write(f'Platt scaling and threshold frozen from the STCS validation set '
                 f'(threshold {thr:.4f}, sensitivity >= {MIN_SENS} on validation). '
                 f'{len(s_idx)} static and {len(d_idx)} longitudinal inputs are absent in HCFMB. '
                 f'95% CIs: {n_boot} patient-clustered bootstrap resamples.\n\n'
                 'Absent predictors: handled like missing values in STCS (STCS cleaning rules, step 04); '
                 'center = predictions averaged over the six Swiss centers. A0 sets the absent predictors of '
                 'the STCS test patients to the same missing values.\n\n')
        fh.write(tbl.to_markdown(index=False) + '\n\n')
        fh.write('AUPRC depends on the event rate (a random model scores the event rate), so compare it '
                 'with the events (%) column, not across cohorts directly.\n\n')
        fh.write('## AUROC by period of the predicted infection\n\n' + piv.round(3).to_markdown() + '\n')
    print('\n' + (OUT / 'report.md').read_text())


if __name__ == '__main__':
    main()