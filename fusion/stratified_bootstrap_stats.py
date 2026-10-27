"""Discrimination of Late-Gated within subgroups, infection types and time bins.

Predictions are averaged across seeds and analysed with the bootstrap of statistical_test.py.
Confidence intervals use a patient-clustered bootstrap with the same number of resamples and seed.
The threshold for sensitivity >= 0.80 is selected once on the full validation set.
Subgroups: recipient sex, donor type (deceased or living) and age at transplantation.
For infection types, the positive patient-months of a type are compared with all negative patient-months.
For infection types, only the AUROC is computed.

Outputs in OUTPUT_DIR: stratified_static.csv, stratified_bacteria.csv, stratified_temporal.csv.
"""

import os
import re
import glob
import time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from concurrent.futures import ProcessPoolExecutor, as_completed
import warnings
warnings.filterwarnings('ignore')


# Paths and settings
SEQ_DIR     = 'outputs_final/seq_gru/predictions'
SEQ_LLR_DIR = 'outputs_final/seq_llr_gru/predictions'
OUTPUT_DIR  = 'outputs_final/paper_stats/stratified'

PATIENT_METADATA_PATH = './create_metadata/patient_metadata.csv'
EPISODE_METADATA_PATH = './create_metadata/infection_episodes.csv'
TRAIN_TABULAR_PATH    = 'local/v3.7/time_step_030d/processed_cleaned/train_cleaned.csv'

LABEL_COL   = 'label_infection_bacteria_0030d'
MODEL_NAME  = 'Late-Gated'
HIDDEN_SIZE = 64
FILE_PREFIX = f'{MODEL_NAME}_h{HIDDEN_SIZE}'

INCLUDE_LOG_ERROR_RATIO = True
LOG_ERROR_RATIO_LABEL   = 'Late-Gated + Log-error ratio'

N_BOOTSTRAP = 10000
BOOT_SEED   = 20260526
MIN_SENS    = 0.80

# Number of parallel processes; strata are independent.
N_JOBS = max(1, (os.cpu_count() or 2) - 1)

# Minimum size of a reported stratum
MIN_STRATUM_N        = 10
MIN_STRATUM_POS      = 10
MIN_STRATUM_PATIENTS = 2

# Time bins in months; 'to': None is the end of follow-up.
TIME_STEP_DIVISOR = 1
TEMPORAL_BINNING = [
    {'from': 0,  'to': 8,    'width': 1},
    {'from': 8,  'to': 12,   'width': 2},
    {'from': 12, 'to': 24,   'width': 3},
    {'from': 24, 'to': 60,   'width': 12},
    {'from': 60, 'to': None, 'width': 120},
]
MAX_TIME_STEP_MONTHS = 128

# Patient subgroups
PATIENT_STRATIFICATIONS = {
    'sex':        {'column': 'Patient Sex__decoded'},
    'donor_type': {'column': 'Donor Type__decoded',
                   'map': {'DBD': 'Deceased', 'DCD': 'Deceased',
                           'Living related': 'Living',
                           'Living unrelated': 'Living'}},
    'age_group':  {'column': 'Patient Age at transplant (years)',
                   'bins':   [0, 50, 65, 200],
                   'labels': ['<50', '50-64', '65+'], 'right': False},
}

# Infection types
# Gram class of each pathogen. Pathogens not listed are not assigned a Gram class.
PATHOGEN_GRAM = {
    'E. coli':                       'Gram-negative',
    'Klebsiella sp':                 'Gram-negative',
    'Pseudomonas aeruginosa':        'Gram-negative',
    'Other enterobacteria':          'Gram-negative',
    'Enterobacter':                  'Gram-negative',
    'Other non-enteric GN bacteria': 'Gram-negative',
    'Haemophilus influenzae':        'Gram-negative',
    'Acinetobacter':                 'Gram-negative',
    'Legionella':                    'Gram-negative',
    'Stenotrophomonas':              'Gram-negative',
    'Bacteroides fragilis':          'Gram-negative',
    'Burkholderia cenocepacia':      'Gram-negative',
    'Enterococcus':                  'Gram-positive',
    'Clostridium sp':                'Gram-positive',
    'St. coagulase negative':        'Gram-positive',
    'Staph aureus':                  'Gram-positive',
    'Streptococcus sp':              'Gram-positive',
    'Other GP bacteria':             'Gram-positive',
    'Pneumococcus':                  'Gram-positive',
    'MSSA':                          'Gram-positive',
    'MRSA':                          'Gram-positive',
    'Actinomyces':                   'Gram-positive',
    'Nocardia':                      'Gram-positive',
}

EPISODE_STRATIFICATIONS = {
    'pathogen_gram':  {'column': 'pathogen_gram',  'min_n': 30},
    'pathogen':       {'column': 'pathogen',       'min_n': 30},
    'infection_site': {'column': 'infection_site', 'min_n': 30},
}


# Loading
def load_and_average(predictions_dir, prefix, split):
    """Return the mean predicted probability across seeds per patient-month, and the number of seeds."""
    if split == 'test':
        pattern = os.path.join(predictions_dir, f'{prefix}_seed*.csv')
        files = [f for f in glob.glob(pattern) if not f.endswith('_val.csv')]
    else:
        pattern = os.path.join(predictions_dir, f'{prefix}_seed*_val.csv')
        files = glob.glob(pattern)
    files = sorted(files)
    if not files:
        raise FileNotFoundError(
            f"No {split} files for prefix '{prefix}' in {predictions_dir}")
    dfs = [pd.read_csv(f)[['patientkey', 'time_step', 'y_true', 'y_prob']]
           for f in files]
    avg = (pd.concat(dfs, ignore_index=True)
             .groupby(['patientkey', 'time_step'], sort=False)
             .agg(y_true=('y_true', 'first'), y_prob=('y_prob', 'mean'))
             .reset_index())
    avg = avg[avg['y_true'].isin([0, 1])].dropna(subset=['y_prob'])
    avg['patientkey'] = avg['patientkey'].astype(str)
    avg['time_step'] = avg['time_step'].astype(int)
    return avg.reset_index(drop=True), len(files)


# Thresholds and metrics
def find_threshold_sens80(y_true, probs, min_sensitivity=MIN_SENS):
    fpr, tpr, thr = roc_curve(y_true, probs)
    mask = tpr >= min_sensitivity
    if not mask.any():
        return float(thr[np.argmin(np.abs(tpr - min_sensitivity))])
    return float(thr[mask][np.argmax((1 - fpr)[mask])])


def sens_at_threshold(y_true, probs, thr):
    pos = y_true == 1
    if pos.sum() == 0:
        return np.nan
    return float(((probs >= thr) & pos).sum() / pos.sum())


def spec_at_threshold(y_true, probs, thr):
    neg = y_true == 0
    if neg.sum() == 0:
        return np.nan
    return float(((probs < thr) & neg).sum() / neg.sum())


def fast_auc(y, p):
    """Return the AUROC from average ranks; equal to sklearn.roc_auc_score and used inside the bootstrap."""
    n = y.shape[0]
    n_pos = int(y.sum())
    n_neg = n - n_pos
    order = np.argsort(p)
    p_sorted = p[order]
    y_sorted = y[order]
    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = p_sorted[1:] != p_sorted[:-1]
    starts = np.flatnonzero(change)
    counts = np.diff(np.append(starts, n))
    group_id = np.cumsum(change) - 1
    avg_rank = (starts + (counts - 1) / 2.0)[group_id] + 1.0
    sum_ranks_pos = avg_rank[y_sorted == 1].sum()
    return (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


# Bootstrap
def _ci(arr):
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return np.nan, np.nan
    return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def bootstrap_job(job):
    """Return point estimates and patient-clustered bootstrap CIs for one stratum."""
    y      = job['y']
    p      = job['p']
    codes  = job['codes']
    thr80  = job['thr80']
    do_spec = job['do_spec']
    n_boot = job['n_boot']
    seed   = job['seed']

    out = {'auroc': float(roc_auc_score(y, p))}
    if do_spec:
        out['spec_at_sens80']  = spec_at_threshold(y, p, thr80)
        out['realized_sens80'] = sens_at_threshold(y, p, thr80)

    n_pats = int(codes.max()) + 1
    order = np.argsort(codes, kind='stable')
    codes_sorted = codes[order]
    starts = np.searchsorted(codes_sorted, np.arange(n_pats), side='left')
    ends   = np.searchsorted(codes_sorted, np.arange(n_pats), side='right')
    pat_rows = [order[starts[c]:ends[c]] for c in range(n_pats)]

    rng = np.random.RandomState(seed)
    A  = np.empty(n_boot)
    SP = np.empty(n_boot)
    SE = np.empty(n_boot)
    for b in range(n_boot):
        samp = rng.randint(0, n_pats, size=n_pats)
        idx = np.concatenate([pat_rows[j] for j in samp])
        yb = y[idx]
        s = int(yb.sum())
        if s == 0 or s == yb.shape[0]:
            A[b] = SP[b] = SE[b] = np.nan
            continue
        pb = p[idx]
        A[b] = fast_auc(yb, pb)
        if do_spec:
            posm = yb == 1
            SE[b] = (pb[posm] >= thr80).sum() / posm.sum()
            SP[b] = (pb[~posm] < thr80).sum() / (~posm).sum()

    a_lo, a_hi = _ci(A)
    out['auroc_ci_low'], out['auroc_ci_high'] = a_lo, a_hi
    if do_spec:
        sp_lo, sp_hi = _ci(SP)
        se_lo, se_hi = _ci(SE)
        out['spec_ci_low'],  out['spec_ci_high']  = sp_lo, sp_hi
        out['realized_sens_ci_low'], out['realized_sens_ci_high'] = se_lo, se_hi
    return {**job['meta'], **out}


# Strata
def _patient_stratum_lookup(patient_meta, spec):
    col = spec['column']
    if col not in patient_meta.columns:
        print(f"    WARNING: '{col}' not in patient_metadata — skipping")
        return None
    pm = patient_meta[['patientkey', col]].copy()
    if 'bins' in spec:
        pm['_stratum'] = pd.cut(pm[col], bins=spec['bins'],
                                labels=spec.get('labels'),
                                right=spec.get('right', True), include_lowest=True)
    elif 'map' in spec:
        pm['_stratum'] = pm[col].map(spec['map'])
    else:
        pm['_stratum'] = pm[col]
    pm = pm[['patientkey', '_stratum']].dropna()
    pm['patientkey'] = pm['patientkey'].astype(str)
    pm['_stratum'] = pm['_stratum'].astype(str)
    return pm


def build_temporal_intervals(binning, max_month):
    intervals = []
    for seg in binning:
        lo = int(seg['from'])
        hi = int(seg['to']) if seg['to'] is not None else max_month + 1
        w  = int(seg['width'])
        e = lo
        while e < hi:
            b_hi = min(e + w, hi)
            label = str(e) if (b_hi - e) == 1 else f'{e}-{b_hi - 1}'
            intervals.append({'lo': e, 'hi': b_hi, 'mid': (e + b_hi - 1) / 2.0,
                              'label': label})
            e = b_hi
    return intervals


def assign_temporal_bin(time_steps, intervals):
    ts = np.asarray(time_steps)
    out = np.full(len(ts), None, dtype=object)
    for iv in intervals:
        m = (ts >= iv['lo']) & (ts < iv['hi'])
        out[m] = iv['label']
    return out


def _sort_key(stratum):
    s = str(stratum)
    m = re.match(r'^<\s*(\d+)', s)
    if m:
        return (0, int(m.group(1)))
    m = re.match(r'^(\d+)\s*\+', s)
    if m:
        return (2, int(m.group(1)))
    m = re.match(r'^(\d+)', s)
    if m:
        return (1, int(m.group(1)))
    return (1, s)


def train_counts_static(train_tab, pm_lookup):
    if train_tab is None or pm_lookup is None:
        return {}
    t = train_tab[['patientkey', LABEL_COL]].copy()
    t['patientkey'] = t['patientkey'].astype(str)
    t = t[t[LABEL_COL].isin([0, 1])]
    t = t.merge(pm_lookup, on='patientkey', how='left').dropna(subset=['_stratum'])
    g = t.groupby('_stratum')[LABEL_COL]
    return {s: {'n_train': int(v.count()), 'n_pos_train': int((v == 1).sum())}
            for s, v in g}


def train_counts_temporal(train_tab, intervals):
    if train_tab is None or 'month' not in train_tab.columns:
        return {}
    t = train_tab[['month', LABEL_COL]].copy()
    t = t[t[LABEL_COL].isin([0, 1])]
    t['_stratum'] = assign_temporal_bin(t['month'].values, intervals)
    t = t.dropna(subset=['_stratum'])
    g = t.groupby('_stratum')[LABEL_COL]
    return {s: {'n_train': int(v.count()), 'n_pos_train': int((v == 1).sum())}
            for s, v in g}


def _make_job(sub, thr80, do_spec, meta):
    """Package one stratum as a bootstrap job."""
    codes, _ = pd.factorize(sub['patientkey'].values)
    return {'y': sub['y_true'].values.astype(np.int8),
            'p': sub['y_prob'].values.astype(np.float64),
            'codes': codes.astype(np.int32),
            'thr80': thr80, 'do_spec': do_spec,
            'n_boot': N_BOOTSTRAP, 'seed': BOOT_SEED,
            'meta': meta}


# Jobs
def enumerate_jobs(variant, df_test, thr80, patient_meta, episode_meta,
                   train_tab, intervals):
    """Return the bootstrap jobs, and the time bins too small to analyse (kept for their counts)."""
    jobs, prefilled = [], []

    for feature, spec in PATIENT_STRATIFICATIONS.items():
        pm = _patient_stratum_lookup(patient_meta, spec)
        if pm is None:
            continue
        d = df_test.merge(pm, on='patientkey', how='left').dropna(subset=['_stratum'])
        tc = train_counts_static(train_tab, pm)
        for s in sorted(d['_stratum'].unique(), key=_sort_key):
            sub = d[d['_stratum'] == s]
            y = sub['y_true'].values.astype(int)
            if len(sub) < MIN_STRATUM_N or len(np.unique(y)) < 2 \
                    or y.sum() < MIN_STRATUM_POS \
                    or sub['patientkey'].nunique() < MIN_STRATUM_PATIENTS:
                continue
            meta = {'kind': 'static', 'variant': variant, 'feature': feature,
                    'stratum': s, 'n_obs': len(sub), 'n_pos': int(y.sum()),
                    **tc.get(s, {'n_train': 0, 'n_pos_train': 0})}
            jobs.append(_make_job(sub, thr80, True, meta))

    d = df_test.copy()
    d['_stratum'] = assign_temporal_bin(d['month'].values, intervals)
    d = d.dropna(subset=['_stratum'])
    tct = train_counts_temporal(train_tab, intervals)
    for iv in intervals:
        s = iv['label']
        sub = d[d['_stratum'] == s]
        if sub.empty:
            continue
        y = sub['y_true'].values.astype(int)
        meta = {'kind': 'temporal', 'variant': variant, 'feature': 'time_step',
                'stratum': s, 'bin_lo': iv['lo'], 'bin_hi': iv['hi'],
                'bin_mid': iv['mid'], 'n_obs': len(sub), 'n_pos': int(y.sum()),
                **tct.get(s, {'n_train': 0, 'n_pos_train': 0})}
        if len(sub) < MIN_STRATUM_N or len(np.unique(y)) < 2 \
                or y.sum() < MIN_STRATUM_POS \
                or sub['patientkey'].nunique() < MIN_STRATUM_PATIENTS:
            prefilled.append({**meta, 'auroc': np.nan, 'auroc_ci_low': np.nan,
                              'auroc_ci_high': np.nan, 'spec_at_sens80': np.nan,
                              'spec_ci_low': np.nan, 'spec_ci_high': np.nan,
                              'realized_sens80': np.nan,
                              'realized_sens_ci_low': np.nan,
                              'realized_sens_ci_high': np.nan})
            continue
        jobs.append(_make_job(sub, thr80, True, meta))

    neg = df_test[df_test['y_true'] == 0]
    n_neg = len(neg)
    for feature, spec in EPISODE_STRATIFICATIONS.items():
        col = spec['column']
        if col not in episode_meta.columns:
            print(f"    WARNING: '{col}' not in episode_metadata — skipping")
            continue
        em = episode_meta[['patientkey', 'time_step', col]].copy()
        em['patientkey'] = em['patientkey'].astype(str)
        em = em.rename(columns={col: '_stratum'})
        pos = df_test[df_test['y_true'] == 1].merge(
            em, on=['patientkey', 'time_step'], how='left').dropna(subset=['_stratum'])
        for s in sorted(pos['_stratum'].unique(), key=_sort_key):
            pos_sub = pos[pos['_stratum'] == s]
            if len(pos_sub) < spec.get('min_n', 30):
                continue
            eval_df = pd.concat([pos_sub, neg], ignore_index=True)
            if eval_df['y_true'].nunique() < 2:
                continue
            meta = {'kind': 'bacteria', 'variant': variant, 'feature': feature,
                    'stratum': s, 'n_pos': int(len(pos_sub)), 'n_neg': int(n_neg)}
            jobs.append(_make_job(eval_df, None, False, meta))

    return jobs, prefilled


# Main
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"\n  Stratified patient-clustered bootstrap — {MODEL_NAME} (h={HIDDEN_SIZE})")
    print(f"  {N_BOOTSTRAP} resamples, seed {BOOT_SEED}, operating point sens>={MIN_SENS}, "
          f"N_JOBS={N_JOBS}\n")

    patient_meta = pd.read_csv(PATIENT_METADATA_PATH)
    patient_meta['patientkey'] = patient_meta['patientkey'].astype(str)
    episode_meta = pd.read_csv(EPISODE_METADATA_PATH)
    episode_meta['patientkey'] = episode_meta['patientkey'].astype(str)
    episode_meta['time_step'] = (episode_meta['time_step']).round().astype(int)
    episode_meta['pathogen'] = episode_meta['pathogen'].map(
        lambda s: re.sub(r'\s+', ' ', str(s)).strip())
    episode_meta['pathogen_gram'] = episode_meta['pathogen'].map(PATHOGEN_GRAM)
    train_tab = pd.read_csv(TRAIN_TABULAR_PATH) \
        if os.path.exists(TRAIN_TABULAR_PATH) else None
    if train_tab is not None:
        train_tab['patientkey'] = train_tab['patientkey'].astype(str)
        train_tab['month'] = (train_tab['time_step'] / TIME_STEP_DIVISOR).round().astype(int)

    variants = [(MODEL_NAME, SEQ_DIR)]
    if INCLUDE_LOG_ERROR_RATIO:
        variants.append((LOG_ERROR_RATIO_LABEL, SEQ_LLR_DIR))

    all_jobs, prefilled_rows = [], []
    for variant, pred_dir in variants:
        print(f"── {variant}  ({pred_dir}) ──")
        df_test, n_seeds = load_and_average(pred_dir, FILE_PREFIX, 'test')
        df_val,  _       = load_and_average(pred_dir, FILE_PREFIX, 'val')
        df_test['month'] = (df_test['time_step'] / TIME_STEP_DIVISOR).round().astype(int)
        ts = np.sort(df_test['time_step'].unique())
        step = int(np.min(np.diff(ts))) if len(ts) > 1 else 0
        thr80 = find_threshold_sens80(df_val['y_true'].values, df_val['y_prob'].values)
        max_month = min(int(df_test['month'].max()), MAX_TIME_STEP_MONTHS)
        intervals = build_temporal_intervals(TEMPORAL_BINNING, max_month)
        jobs, pre = enumerate_jobs(variant, df_test, thr80, patient_meta,
                                   episode_meta, train_tab, intervals)
        print(f"   {n_seeds} seeds, {df_test['patientkey'].nunique()} patients, "
              f"{int(df_test['y_true'].sum())} pos rows, thr80={thr80:.4f}")
        print(f"   time_step step={step} (÷{TIME_STEP_DIVISOR} → months 0..{max_month}), "
              f"{len(jobs)} strata to bootstrap")
        all_jobs += jobs
        prefilled_rows += pre

    total = len(all_jobs)
    print(f"\n  Total strata to bootstrap: {total}  "
          f"(+{len(prefilled_rows)} small temporal bins kept for counts only)\n")

    results = []
    t0 = time.time()

    def _progress(done, meta):
        el = time.time() - t0
        eta = el / done * (total - done) if done else 0
        tag = f"{meta['variant']} / {meta['feature']}={meta['stratum']}"
        print(f"  [{done:>3}/{total}] {tag:<55} "
              f"elapsed {el:6.1f}s  ETA {eta:6.1f}s")

    if N_JOBS <= 1:
        for i, job in enumerate(all_jobs, 1):
            results.append(bootstrap_job(job))
            _progress(i, job['meta'])
    else:
        with ProcessPoolExecutor(max_workers=N_JOBS) as ex:
            futs = {ex.submit(bootstrap_job, job): job['meta'] for job in all_jobs}
            for i, fut in enumerate(as_completed(futs), 1):
                results.append(fut.result())
                _progress(i, futs[fut])

    results += prefilled_rows
    rdf = pd.DataFrame(results)

    static_cols = ['variant', 'feature', 'stratum', 'n_obs', 'n_pos',
                   'n_train', 'n_pos_train',
                   'auroc', 'auroc_ci_low', 'auroc_ci_high',
                   'spec_at_sens80', 'spec_ci_low', 'spec_ci_high',
                   'realized_sens80', 'realized_sens_ci_low', 'realized_sens_ci_high']
    temporal_cols = ['variant', 'feature', 'stratum', 'bin_lo', 'bin_hi', 'bin_mid',
                     'n_obs', 'n_pos', 'n_train', 'n_pos_train',
                     'auroc', 'auroc_ci_low', 'auroc_ci_high',
                     'spec_at_sens80', 'spec_ci_low', 'spec_ci_high',
                     'realized_sens80', 'realized_sens_ci_low', 'realized_sens_ci_high']
    bacteria_cols = ['variant', 'feature', 'stratum', 'n_pos', 'n_neg',
                     'auroc', 'auroc_ci_low', 'auroc_ci_high']

    def _save(kind, cols, fname, sort_cols):
        sub = rdf[rdf['kind'] == kind].copy() if 'kind' in rdf.columns else rdf.iloc[0:0]
        for c in cols:
            if c not in sub.columns:
                sub[c] = np.nan
        if not sub.empty and sort_cols:
            sub = sub.sort_values(sort_cols)
        sub = sub[cols]
        path = os.path.join(OUTPUT_DIR, fname)
        sub.to_csv(path, index=False)
        print(f"  Saved: {path}  ({len(sub)} rows)")

    print()
    _save('static',   static_cols,   'stratified_static.csv',   ['variant', 'feature', 'stratum'])
    _save('bacteria', bacteria_cols, 'stratified_bacteria.csv', ['variant', 'feature', 'stratum'])
    _save('temporal', temporal_cols, 'stratified_temporal.csv', ['variant', 'bin_lo'])
    print(f"\n  Done in {time.time() - t0:.1f}s.\n")


if __name__ == '__main__':
    main()