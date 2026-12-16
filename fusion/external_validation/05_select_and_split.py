"""Step 05: HCFMB analysis cohort and the fixed test and development sets.

The test set is stratified by infection during follow-up, donor type and follow-up length.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ev_config import (out_dir, STCS_RAW, STCS_CLEANED, TARGET_COL, EXCLUDE_TRANSPLANTED_ELSEWHERE,
                       TEST_FRACTION, SPLIT_SEED)

OUT = out_dir('05_split')
IN_03 = out_dir('03_schema')
IN_04 = out_dir('04_cleaned')
PERIODS = [(0, 1, 'month 1'), (2, 6, 'months 2-6'), (7, 12, 'months 7-12'),
           (13, 24, 'year 2'), (25, 999, 'years 3-10')]


def patient_table(raw, clean, info=None):
    """One row per patient: baseline values, follow-up and outcomes."""
    first = raw.sort_values(['patientkey', 'time_step']).groupby('patientkey').first()
    lab = clean[clean[TARGET_COL].isin([0, 1])]
    t = pd.DataFrame({
        'age': first['Patient Age at transplant (years)'],
        'female': (first['Patient Sex'] == 0).astype(float),
        'living_donor': first['Donor Type'].isin([2, 3]).astype(float),
        'cold_ischemia_h': first['Cold ischemia time (hours)'],
        're_transplant': (first['Re-transplant'] == 1).astype(float),
        'followup_years': clean.groupby('patientkey')['obs_end_days'].max() / 365.25,
        'patient_months': lab.groupby('patientkey').size(),
        'events': lab.groupby('patientkey')[TARGET_COL].sum(),
    })
    t['any_infection'] = (t['events'] > 0).astype(float)
    if info is not None:
        t['transplanted_elsewhere'] = info['transplanted_elsewhere'].reindex(t.index)
    return t


def strata(t):
    fu = pd.cut(t['followup_years'], [-1, 2, 5, 100], labels=['<2y', '2-5y', '>=5y'], right=False)
    return (t['any_infection'].astype(int).astype(str) + '|' + t['living_donor'].astype(int).astype(str)
            + '|' + fu.astype(str))


def smd(a, b):
    a, b = a.dropna(), b.dropna()
    sd = np.sqrt((a.var() + b.var()) / 2)
    return (a.mean() - b.mean()) / sd if sd > 0 else 0.0


def describe(name, t, months):
    lab = months[months[TARGET_COL].isin([0, 1])]
    r = {'group': name, 'patients': len(t), 'patient_months': int(t['patient_months'].sum()),
         'events': int(t['events'].sum()), 'event_rate_%': 100 * t['events'].sum() / t['patient_months'].sum(),
         'any_infection_%': 100 * t['any_infection'].mean(), 'age_median': t['age'].median(),
         'female_%': 100 * t['female'].mean(), 'living_donor_%': 100 * t['living_donor'].mean(),
         'cold_ischemia_h_median': t['cold_ischemia_h'].median(), 're_transplant_%': 100 * t['re_transplant'].mean(),
         'followup_years_median': t['followup_years'].median()}
    month = lab['time_step'] + 1
    for lo, hi, p in PERIODS:
        s = lab[(month >= lo) & (month <= hi)][TARGET_COL]
        r[f'event_rate_% {p}'] = 100 * s.mean()
    return r


def main():
    raw = pd.read_parquet(IN_03 / 'brazil_raw.parquet')
    clean = pd.read_parquet(IN_04 / 'brazil_cleaned.parquet')
    info = pd.read_csv(IN_03 / 'patient_info.csv', index_col=0)
    t = patient_table(raw, clean, info)

    # 1. Cohort
    excluded = pd.Series(False, index=t.index)
    if EXCLUDE_TRANSPLANTED_ELSEWHERE:
        excluded = t['transplanted_elsewhere'] == 1
    cohort = t[~excluded].copy()

    # 2. Stratified split by patient
    cohort['stratum'] = strata(cohort)
    small = cohort['stratum'].value_counts()
    small = small[small < 4].index                      # strata too small to split are merged
    cohort.loc[cohort['stratum'].isin(small), 'stratum'] = 'merged'
    dev_keys, test_keys = train_test_split(cohort.index.values, test_size=TEST_FRACTION,
                                           stratify=cohort['stratum'], random_state=SPLIT_SEED)
    role = pd.Series('excluded', index=t.index)
    role[test_keys] = 'test'
    role[dev_keys] = 'development'

    split = t.assign(role=role, stratum=strata(t)).reset_index(names='patientkey')
    split = split[['patientkey', 'role', 'stratum', 'any_infection', 'living_donor', 'followup_years',
                   'transplanted_elsewhere', 'patient_months', 'events']]
    split.to_csv(OUT / 'split.csv', index=False)

    # 3. Comparison of the test and development sets with the STCS test set
    st_keys = pd.read_parquet(STCS_CLEANED['test'], columns=['patientkey'])['patientkey'].unique()
    st_raw = pd.read_parquet(STCS_RAW['test'])
    st_raw = st_raw[st_raw['patientkey'].isin(st_keys)]
    st_clean = pd.read_parquet(STCS_CLEANED['test'])
    st = patient_table(st_raw, st_clean)

    groups = {'HCFMB test': (t.loc[test_keys], clean[clean.patientkey.isin(test_keys)]),
              'HCFMB development': (t.loc[dev_keys], clean[clean.patientkey.isin(dev_keys)]),
              'STCS test': (st, st_clean)}
    if excluded.any():
        k = t.index[excluded]
        groups['HCFMB excluded (transplanted elsewhere)'] = (t.loc[k], clean[clean.patientkey.isin(k)])
    bal = pd.DataFrame([describe(n, a, b) for n, (a, b) in groups.items()]).set_index('group').T
    bal.to_csv(OUT / 'balance.csv')

    vars_ = ['age', 'female', 'living_donor', 'cold_ischemia_h', 're_transplant', 'followup_years',
             'any_infection']
    smds = pd.DataFrame({'test vs development': [smd(t.loc[test_keys, v], t.loc[dev_keys, v]) for v in vars_],
                         'test vs STCS test': [smd(t.loc[test_keys, v], st[v]) for v in vars_]},
                        index=vars_).round(3)
    smds.to_csv(OUT / 'smd.csv')

    n_strata = cohort['stratum'].nunique()
    with open(OUT / 'report.md', 'w') as fh:
        fh.write('# Step 05 — HCFMB cohort and fixed test / development split\n\n')
        fh.write(f'- eligible transplants (step 03): {len(t)}\n'
                 f'- excluded, transplanted at another center: {int(excluded.sum())} '
                 f'(EXCLUDE_TRANSPLANTED_ELSEWHERE = {EXCLUDE_TRANSPLANTED_ELSEWHERE})\n'
                 f'- analysis cohort: {len(cohort)} -> test {len(test_keys)} ({TEST_FRACTION:.0%}), '
                 f'development {len(dev_keys)}\n'
                 f'- stratified random split by patient on any infection x donor type x follow-up length '
                 f'({n_strata} strata, seed {SPLIT_SEED})\n\n')
        fh.write('## Cohort description\n\n' + bal.round(2).to_markdown() + '\n\n')
        fh.write('## Standardized mean differences (|SMD| < 0.1 = balanced)\n\n'
                 'Test vs development checks the split; test vs STCS test describes the case-mix difference '
                 '(expected, not corrected).\n\n' + smds.to_markdown() + '\n')
    print((OUT / 'report.md').read_text())


if __name__ == '__main__':
    main()