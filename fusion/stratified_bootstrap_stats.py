"""Discrimination of Late-Gated within subgroups of the test set (figure 5, appendix figures 2 and 4).

Test predictions are averaged across seeds per patient-month. Each patient-month is assigned to:
  static    recipient sex, age at transplantation, donor type (deceased or living), transplant center
  temporal  month since transplantation (bins of TEMPORAL_BINNING)
  bacteria  Gram class and pathogen (from species_next_30d) and infection site (from the episode table);
            the positive patient-months of each stratum are compared with all negative patient-months
The AUROC of each stratum gets a 95% CI from N_BOOTSTRAP resamples of patients.

Outputs in OUTPUT_DIR: stratified_overall.csv, stratified_static.csv, stratified_temporal.csv,
stratified_bacteria.csv
"""

import os
import re
import json
import glob
import time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from concurrent.futures import ProcessPoolExecutor, as_completed


# Settings
OUTPUT_DIR = 'outputs_final/paper_stats/stratified'

MODEL_NAME = 'Late-Gated'
FILE_PREFIX = 'Late-Gated_h64'
SEQ_DIR = 'outputs_final/seq_gru/predictions'

DATA_DIR = 'local/v3.8/time_step_030d/'          # v3.8: same patient-months as v3.7, plus species_next_30d
TEST_RAW_PATH = DATA_DIR + 'test.parquet'
MAPPINGS_PATH = DATA_DIR + 'categorical_mappings.json'
EPISODE_PATH = './create_metadata/infection_episodes.csv'

SPECIES_COL = 'species_next_30d'

N_BOOTSTRAP = 10000
BOOT_SEED = 20260526
N_JOBS = max(1, (os.cpu_count() or 2) - 1)

MIN_STRATUM_N = 10          # static and temporal strata: minimum patient-months
MIN_STRATUM_POS = 10        # static and temporal strata: minimum positive patient-months
MIN_STRATUM_PATIENTS = 2    # minimum patients (positive patients for bacteria strata)
MIN_BACTERIA_POS = 30       # bacteria strata: minimum positive patient-months

# Static strata; 'decode' is the key in categorical_mappings.json.
PATIENT_STRATIFICATIONS = {
    'sex':        {'column': 'Patient Sex', 'decode': 'Patient Sex'},
    'donor_type': {'column': 'Donor Type', 'decode': 'Donor Type',
                   'map': {'DBD': 'Deceased', 'DCD': 'Deceased',
                           'Living related': 'Living', 'Living unrelated': 'Living'}},
    'age_group':  {'column': 'Patient Age at transplant (years)',
                   'bins': [0, 50, 65, 200], 'labels': ['<50', '50-64', '65+'],
                   'right': False},
    'procedure_provider': {'column': 'Procedure provider', 'decode': 'Procedure provider'},
}

TEMPORAL_BINNING = [                       # months; 'to': None = end of follow-up
    {'from': 0,  'to': 8,    'width': 1},
    {'from': 8,  'to': 12,   'width': 2},
    {'from': 12, 'to': 24,   'width': 3},
    {'from': 24, 'to': 60,   'width': 12},
    {'from': 60, 'to': None, 'width': 120},
]
MAX_MONTH = 128

PATHOGEN_GRAM = {
    'E. coli': 'Gram-negative', 'Klebsiella sp': 'Gram-negative',
    'Pseudomonas aeruginosa': 'Gram-negative', 'Other enterobacteria': 'Gram-negative',
    'Enterobacter': 'Gram-negative', 'Other non-enteric GN bacteria': 'Gram-negative',
    'Haemophilus influenzae': 'Gram-negative', 'Acinetobacter': 'Gram-negative',
    'Legionella': 'Gram-negative', 'Stenotrophomonas': 'Gram-negative',
    'Bacteroides fragilis': 'Gram-negative', 'Burkholderia cenocepacia': 'Gram-negative',
    'Enterococcus': 'Gram-positive', 'Clostridium sp': 'Gram-positive',
    'St. coagulase negative': 'Gram-positive', 'Staph aureus': 'Gram-positive',
    'Streptococcus sp': 'Gram-positive', 'Other GP bacteria': 'Gram-positive',
    'Pneumococcus': 'Gram-positive', 'MSSA': 'Gram-positive', 'MRSA': 'Gram-positive',
    'Actinomyces': 'Gram-positive', 'Nocardia': 'Gram-positive',
}


def _norm(s):
    """Collapse repeated spaces."""
    return re.sub(r'\s+', ' ', s).strip() if isinstance(s, str) else np.nan


def _sort_key(s):
    """Order strata such as '<50', '50-64', '65+'."""
    s = str(s)
    for pat, rank in ((r'^<\s*(\d+)', 0), (r'^(\d+)\s*\+', 2), (r'^(\d+)', 1)):
        m = re.match(pat, s)
        if m:
            return (rank, int(m.group(1)), '')
    return (1, 0, s)


# Data

def load_predictions(pred_dir):
    """Test predictions averaged across seeds per patient-month."""
    files = sorted(f for f in glob.glob(os.path.join(pred_dir, f'{FILE_PREFIX}_seed*.csv'))
                   if not f.endswith('_val.csv'))
    df = pd.concat([pd.read_csv(f, usecols=['patientkey', 'time_step', 'y_true', 'y_prob'])
                    for f in files], ignore_index=True)
    df['patientkey'] = df['patientkey'].astype(str)
    df['time_step'] = df['time_step'].astype(int)
    df = (df.groupby(['patientkey', 'time_step'], sort=False)
            .agg(y_true=('y_true', 'first'), y_prob=('y_prob', 'mean')).reset_index())
    df = df[df['y_true'].isin([0, 1])].dropna(subset=['y_prob'])
    df['y_true'] = df['y_true'].astype(int)
    return df.reset_index(drop=True), len(files)


def load_strata_sources():
    """Patient table (static strata) and per-patient-month lookups (bacteria strata)."""
    with open(MAPPINGS_PATH) as f:
        mappings = json.load(f)
    static_cols = list({s['column'] for s in PATIENT_STRATIFICATIONS.values()})
    raw = pd.read_parquet(TEST_RAW_PATH,
                          columns=['patientkey', 'time_step', SPECIES_COL] + static_cols)
    raw['patientkey'] = raw['patientkey'].astype(str)
    raw['time_step'] = raw['time_step'].astype(int)
    raw = raw.sort_values(['patientkey', 'time_step'])

    # Static values from the earliest row of each patient, decoded
    patients = raw.drop_duplicates('patientkey')[['patientkey'] + static_cols].copy()
    for feat, spec in PATIENT_STRATIFICATIONS.items():
        col = spec['column']
        if 'decode' in spec:
            codes = {int(k): v for k, v in mappings[spec['decode']].items()}
            vals = pd.to_numeric(patients[col], errors='coerce')
            patients[col] = vals.map(lambda v: codes.get(int(v)) if pd.notna(v) else np.nan)
        if 'bins' in spec:
            st = pd.cut(patients[col], bins=spec['bins'], labels=spec['labels'],
                        right=spec.get('right', True), include_lowest=True)
        elif 'map' in spec:
            st = patients[col].map(spec['map'])
        else:
            st = patients[col]
        patients[feat] = st.astype(object).where(st.notna(), np.nan)
    patients = patients[['patientkey'] + list(PATIENT_STRATIFICATIONS)]

    # Bacteria of each patient-month from species_next_30d ('B:<name>' tokens)
    win = ['patientkey', 'time_step']
    bact = raw[win + [SPECIES_COL]].dropna(subset=[SPECIES_COL]).copy()
    bact['pathogen'] = bact[SPECIES_COL].str.split('|')
    bact = bact.explode('pathogen')
    bact = bact[bact['pathogen'].str.startswith('B:', na=False)]
    bact['pathogen'] = bact['pathogen'].str[2:].map(_norm)
    bact = bact.dropna(subset=['pathogen'])[win + ['pathogen']].drop_duplicates()
    bact['pathogen_gram'] = bact['pathogen'].map(PATHOGEN_GRAM)

    # Infection site: episodes matching the patient-month on time step and pathogen
    ep = pd.read_csv(EPISODE_PATH, usecols=['patientkey', 'time_step', 'pathogen',
                                            'infection_site'])
    ep['patientkey'] = ep['patientkey'].astype(str)
    ep['time_step'] = ep['time_step'].round().astype(int)
    ep['pathogen'] = ep['pathogen'].map(_norm)
    ep['infection_site'] = ep['infection_site'].map(_norm)
    site = bact[win + ['pathogen']].merge(ep, on=win + ['pathogen'], how='inner')

    lookups = {}
    for feat, src in (('pathogen_gram', bact), ('pathogen', bact), ('infection_site', site)):
        lookups[feat] = (src[win + [feat]].dropna().rename(columns={feat: '_stratum'})
                         .drop_duplicates().reset_index(drop=True))
    return patients, lookups


# AUROC and patient-clustered bootstrap

def fast_auc(y, p):
    """Rank-based AUROC with average ranks for ties (equals roc_auc_score)."""
    n, n_pos = y.shape[0], int(y.sum())
    order = np.argsort(p)
    ps, ys = p[order], y[order]
    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = ps[1:] != ps[:-1]
    starts = np.flatnonzero(change)
    counts = np.diff(np.append(starts, n))
    rank = (starts + (counts - 1) / 2.0)[np.cumsum(change) - 1] + 1.0
    return (rank[ys == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * (n - n_pos))


def bootstrap_job(job):
    """AUROC of one stratum with its patient-clustered bootstrap 95% CI."""
    y, p, codes = job['y'], job['p'], job['codes']
    n_pats = int(codes.max()) + 1
    order = np.argsort(codes, kind='stable')
    bounds = np.searchsorted(codes[order], np.arange(n_pats + 1))
    pat_rows = [order[bounds[c]:bounds[c + 1]] for c in range(n_pats)]

    rng = np.random.RandomState(BOOT_SEED)
    aucs = []
    for _ in range(N_BOOTSTRAP):
        idx = np.concatenate([pat_rows[j] for j in rng.randint(0, n_pats, size=n_pats)])
        yb = y[idx]
        if 0 < yb.sum() < len(yb):
            aucs.append(fast_auc(yb, p[idx]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return {**job['meta'], 'auroc': float(roc_auc_score(y, p)),
            'auroc_ci_low': float(lo), 'auroc_ci_high': float(hi)}


def _job(sub, meta):
    codes, _ = pd.factorize(sub['patientkey'].values)
    return {'y': sub['y_true'].values.astype(np.int8),
            'p': sub['y_prob'].values.astype(np.float64),
            'codes': codes.astype(np.int32), 'meta': meta}


# Strata

def temporal_intervals(max_month):
    """(first month, end month, label) of each temporal bin."""
    out = []
    for seg in TEMPORAL_BINNING:
        hi = seg['to'] if seg['to'] is not None else max_month + 1
        e = seg['from']
        while e < hi:
            b = min(e + seg['width'], hi)
            out.append((e, b, str(e) if b - e == 1 else f'{e}-{b - 1}'))
            e = b
    return out


def _ok(sub):
    y = sub['y_true'].values
    return (len(sub) >= MIN_STRATUM_N and MIN_STRATUM_POS <= y.sum() < len(y)
            and sub['patientkey'].nunique() >= MIN_STRATUM_PATIENTS)


def _counts(sub):
    return {'n_obs': len(sub), 'n_pos': int(sub['y_true'].sum()),
            'n_patients': sub['patientkey'].nunique()}


def build_jobs(variant, df, patients, lookups):
    """One bootstrap job per stratum."""
    jobs = [_job(df, {'kind': 'overall', 'variant': variant, **_counts(df)})]

    d = df.merge(patients, on='patientkey', how='left')
    for feat in PATIENT_STRATIFICATIONS:
        for s in sorted(d[feat].dropna().unique(), key=_sort_key):
            sub = d[d[feat] == s]
            if _ok(sub):
                jobs.append(_job(sub, {'kind': 'static', 'variant': variant,
                                       'feature': feat, 'stratum': s, **_counts(sub)}))

    max_month = min(int(df['time_step'].max()), MAX_MONTH)
    for lo, hi, label in temporal_intervals(max_month):
        sub = df[(df['time_step'] >= lo) & (df['time_step'] < hi)]
        if _ok(sub):
            jobs.append(_job(sub, {'kind': 'temporal', 'variant': variant, 'stratum': label,
                                   'bin_lo': lo, 'bin_hi': hi, **_counts(sub)}))

    neg = df[df['y_true'] == 0]
    pos = df[df['y_true'] == 1]
    for feat, lk in lookups.items():
        p = pos.merge(lk, on=['patientkey', 'time_step'], how='inner')
        for s in sorted(p['_stratum'].unique(), key=_sort_key):
            ps = p[p['_stratum'] == s].drop(columns='_stratum')
            if len(ps) >= MIN_BACTERIA_POS and ps['patientkey'].nunique() >= MIN_STRATUM_PATIENTS:
                jobs.append(_job(pd.concat([ps, neg], ignore_index=True),
                                 {'kind': 'bacteria', 'variant': variant, 'feature': feat,
                                  'stratum': s, 'n_pos': len(ps),
                                  'n_pos_patients': ps['patientkey'].nunique(),
                                  'n_neg': len(neg)}))
    return jobs


# Main

COLUMNS = {
    'overall':  ['variant', 'n_obs', 'n_pos', 'n_patients'],
    'static':   ['variant', 'feature', 'stratum', 'n_obs', 'n_pos', 'n_patients'],
    'temporal': ['variant', 'stratum', 'bin_lo', 'bin_hi', 'n_obs', 'n_pos', 'n_patients'],
    'bacteria': ['variant', 'feature', 'stratum', 'n_pos', 'n_pos_patients', 'n_neg'],
}
FEATURE_ORDER = {f: i for i, f in enumerate(
    list(PATIENT_STRATIFICATIONS) + ['pathogen_gram', 'pathogen', 'infection_site'])}


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    patients, lookups = load_strata_sources()
    df, n_seeds = load_predictions(SEQ_DIR)
    jobs = build_jobs(MODEL_NAME, df, patients, lookups)
    print(f"  {MODEL_NAME}: {n_seeds} seeds, {len(df)} patient-months, {int(df['y_true'].sum())} positive")
    print(f"  Bootstrapping {len(jobs)} strata ({N_BOOTSTRAP} resamples each)")
    t0 = time.time()
    if N_JOBS <= 1:
        results = [bootstrap_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=N_JOBS) as ex:
            futs = [ex.submit(bootstrap_job, j) for j in jobs]
            results = []
            for i, f in enumerate(as_completed(futs), 1):
                results.append(f.result())
                print(f"    {i}/{len(jobs)}  {time.time() - t0:6.1f}s", end='\r')
    print()

    res = pd.DataFrame(results)
    for kind, cols in COLUMNS.items():
        sub = res[res['kind'] == kind]
        sub = sub[cols + ['auroc', 'auroc_ci_low', 'auroc_ci_high']].copy()
        for c in cols:
            if c.startswith(('n_', 'bin_')):
                sub[c] = sub[c].astype(int)
        if kind == 'temporal':
            sub = sub.sort_values(['variant', 'bin_lo'])
        elif kind != 'overall':
            sub = sub.assign(_f=sub['feature'].map(FEATURE_ORDER),
                             _s=sub['stratum'].map(_sort_key)) \
                     .sort_values(['variant', '_f', '_s']).drop(columns=['_f', '_s'])
        path = os.path.join(OUTPUT_DIR, f'stratified_{kind}.csv')
        sub.to_csv(path, index=False)
        print(f"  Saved: {path}  ({len(sub)} rows)")
    print(f"  Done in {time.time() - t0:.1f}s")


if __name__ == '__main__':
    main()