"""Cohort, follow-up and split numbers of the manuscript, Table 1 and Supplementary Table 8.

The analytic cohort contains the patients with at least one patient-month with a 0/1 label.
Follow-up is the number of evaluable patient-months, including the pre-transplant month.

Outputs in the working directory:
  cohort_summary.txt, cohort_summary.json, table1_analytic.csv, table1_all_patients.csv, supp_table8.txt
"""

import json
import sys
from collections import Counter

import pandas as pd

from fusion_config import TRAIN_CSV, VAL_CSV, TEST_CSV, PATIENT_KEY, TARGET_COL, TIME_STEP

# Settings
MAPPING_FILE = 'local/v3.7/time_step_030d/categorical_mappings.json'
MISSING_CODE = -1
CENSOR_CODE = -100
DAYS_PER_STEP = 30
DAYS_PER_YEAR = 365.25
FOLLOWUP_CAP_STEPS = 121  # maximum follow-up (10 years)

CONT_VARS = [
    'Patient Age at transplant (years)',
    'Donor Age at transplant (years)',
    'Cold ischemia time (hours)',
]
CAT_VARS = [
    'Patient Sex', 'Patient Ethnicity', 'Patient Blood group',
    'Dialysis Type (Pre-Tx)',
    'Donor Type', 'Donor Sex', 'Donor Blood group',
    'Delayed graft function',
    'Procedure provider',
]
# Labels of binary variables without an entry in categorical_mappings.json
BINARY_LABELS = {'Delayed graft function': {0: 'No', 1: 'Yes'}}

SPLITS = {'train': TRAIN_CSV, 'validation': VAL_CSV, 'test': TEST_CSV}


# Printed output is also written to cohort_summary.txt.
class Tee:
    """Write to the console and to a file."""
    def __init__(self, path):
        self.f = open(path, 'w')
        self.out = sys.stdout
    def write(self, s):
        self.out.write(s); self.f.write(s)
    def flush(self):
        self.out.flush(); self.f.flush()

sys.stdout = Tee('cohort_summary.txt')


def section(title):
    """Print a section header."""
    print('\n' + '=' * 78 + '\n' + title + '\n' + '=' * 78)


# Load
frames = {}
for name, path in SPLITS.items():
    df = pd.read_csv(path)
    df['split'] = name
    frames[name] = df
df_all = pd.concat(frames.values(), ignore_index=True)

PK, T, TS = PATIENT_KEY, TARGET_COL, TIME_STEP
valid_mask = df_all[T].isin([0, 1])
summary = {}

# 1. Cohort
section('1. COHORT')
n_pat = df_all[PK].nunique()
print('patients in files            :', n_pat)
print('transplant year, min / max   :', int(df_all['Transplantation year'].min()),
      '/', int(df_all['Transplantation year'].max()))
ages = df_all.drop_duplicates(PK)['Patient Age at transplant (years)']
print('age at transplant, min / max :', ages.min(), '/', ages.max(), '| n < 18 :', int((ages < 18).sum()))
summary.update(n_patients_in_files=int(n_pat),
               tx_year_min=int(df_all['Transplantation year'].min()),
               tx_year_max=int(df_all['Transplantation year'].max()),
               age_min=float(ages.min()), age_max=float(ages.max()))

# 2. Evaluable patients
section('2. EVALUABLE PATIENTS (>= 1 patient-month with label in {0,1})')
evaluable_pats = set(df_all.loc[valid_mask, PK].unique())
non_eval_pats = set(df_all[PK].unique()) - evaluable_pats
print('evaluable patients      :', len(evaluable_pats))
print('non-evaluable patients  :', len(non_eval_pats))
summary.update(n_analytic=len(evaluable_pats), n_non_evaluable=len(non_eval_pats))

print('\n-- audit of non-evaluable patients --')
ne = df_all[df_all[PK].isin(non_eval_pats)]
rows_per_pat = ne.groupby(PK).size()
print('rows per patient (count) :', dict(sorted(Counter(rows_per_pat).items())))
print('time steps present       :', sorted(ne[TS].unique().tolist()))
print('labels present           :', sorted(ne[T].unique().tolist()))
all_censored = ne.groupby(PK)[T].apply(lambda s: bool((s == CENSOR_CODE).all()))
print('patients whose every row is -100          :', int(all_censored.sum()), '/', len(non_eval_pats))
max_steps = ne.groupby(PK)[TS].max()
print('max time step among them                  :', dict(sorted(Counter(max_steps).items())))
by_split = ne.drop_duplicates(PK)['split'].value_counts().to_dict()
print('non-evaluable patients per split          :', by_split)
summary['non_evaluable_all_rows_censored'] = int(all_censored.sum())
summary['non_evaluable_per_split'] = by_split

print('\n-- censoring is terminal? (no 0/1 label after the first -100, per patient) --')
def censor_terminal(g):
    """Return True if no 0/1 label follows the first censored patient-month."""
    g = g.sort_values(TS)
    lab = g[T].values
    idx = (lab == CENSOR_CODE).argmax() if (lab == CENSOR_CODE).any() else None
    return True if idx is None else not ((lab[idx:] == 0) | (lab[idx:] == 1)).any()
viol = (~df_all.groupby(PK).apply(censor_terminal)).sum()
print('patients with a 0/1 label AFTER a censored row :', int(viol), '(must be 0)')
summary['censor_not_terminal_patients'] = int(viol)

# 3. Follow-up
section('3. FOLLOW-UP (analytic cohort)')
an = df_all[df_all[PK].isin(evaluable_pats)]
MIN_TS = int(df_all[TS].min())
print(f'minimum time_step in the data = {MIN_TS}  (this is the baseline row; '
      f'follow-up = max time_step - {MIN_TS} + 1 patient-months, baseline included)')
summary['min_time_step'] = MIN_TS

def describe_fu(fu, label):
    """Print and return the follow-up distribution in patient-months and years."""
    q1, med, q3 = fu.quantile([0.25, 0.5, 0.75])
    yrs = lambda m: m * DAYS_PER_STEP / DAYS_PER_YEAR
    print(f'{label}')
    print(f'  patient-months : median {med:.0f} [IQR {q1:.0f}–{q3:.0f}], min {fu.min()}, max {fu.max()}')
    print(f'  years          : median {yrs(med):.1f} [IQR {yrs(q1):.1f}–{yrs(q3):.1f}], max {yrs(fu.max()):.1f}')
    print(f'  patients at cap ({FOLLOWUP_CAP_STEPS}) : {int((fu == FOLLOWUP_CAP_STEPS).sum())} '
          f'({100 * (fu == FOLLOWUP_CAP_STEPS).mean():.1f}%)')
    return dict(median_months=float(med), iqr_months=[float(q1), float(q3)], max_months=int(fu.max()),
                median_years=round(yrs(med), 1), iqr_years=[round(yrs(q1), 1), round(yrs(q3), 1)],
                max_years=round(yrs(fu.max()), 1), n_at_cap=int((fu == FOLLOWUP_CAP_STEPS).sum()))

# (a) Evaluable patient-months, including the pre-transplant month (reported)
fu_eval = an[an[T].isin([0, 1])].groupby(PK)[TS].max() - MIN_TS + 1
summary['followup_evaluable_rows'] = describe_fu(fu_eval, '(a) evaluable patient-months incl. baseline  <- REPORT THIS')
# (b) All patient-months, including censored ones
fu_all = an.groupby(PK)[TS].max() - MIN_TS + 1
summary['followup_all_rows'] = describe_fu(fu_all, '(b) all rows incl. censored rows (for comparison)')
print('\nfollow-up distribution (a), patient-months -> patients:')
print(fu_eval.value_counts().sort_index().to_string())

# 4. Splits
section('4. SPLITS')
sets = {k: set(v[PK].unique()) for k, v in frames.items()}
print('overlap train∩val / train∩test / val∩test :',
      len(sets['train'] & sets['validation']), len(sets['train'] & sets['test']),
      len(sets['validation'] & sets['test']), '(all must be 0)')

hdr = f'{"split":<12}{"patients":>9}{"%":>7}{"evaluable":>11}{"ever-inf":>10}{"ever% (eval)":>14}'
print('\n' + hdr)
tot = sum(v[PK].nunique() for v in frames.values())
split_rows = {}
for name, df in frames.items():
    n = df[PK].nunique()
    n_eval = df.loc[df[T].isin([0, 1]), PK].nunique()
    ever = df.loc[df[T] == 1, PK].nunique()
    print(f'{name:<12}{n:>9}{100 * n / tot:>6.1f}%{n_eval:>11}{ever:>10}{100 * ever / n_eval:>13.1f}%')
    split_rows[name] = dict(patients=int(n), evaluable_patients=int(n_eval), ever_infected=int(ever),
                            ever_infected_pct_of_evaluable=round(100 * ever / n_eval, 1))
print(f'{"TOTAL":<12}{tot:>9}')

print(f'\n{"split":<12}{"evaluable PM":>13}{"neg":>9}{"pos":>8}{"pos %":>8}{"censored PM":>13}')
for name, df in frames.items():
    t = df[T]
    n_valid, n_pos, n_neg = int(t.isin([0, 1]).sum()), int((t == 1).sum()), int((t == 0).sum())
    n_cens = int((~t.isin([0, 1])).sum())
    print(f'{name:<12}{n_valid:>13}{n_neg:>9}{n_pos:>8}{100 * n_pos / n_valid:>7.2f}%{n_cens:>13}')
    split_rows[name].update(evaluable_pm=n_valid, pos_pm=n_pos, neg_pm=n_neg,
                            pos_pct=round(100 * n_pos / n_valid, 2), censored_pm=n_cens)
tv = valid_mask.sum(); tp = (df_all[T] == 1).sum()
print(f'{"TOTAL":<12}{int(tv):>13}{int(tv - tp):>9}{int(tp):>8}{100 * tp / tv:>7.2f}%'
      f'{int((~valid_mask).sum()):>13}')
summary['splits'] = split_rows
summary['total_evaluable_pm'] = int(tv); summary['total_pos_pm'] = int(tp)

pm_per_pat = an[valid_mask.loc[an.index]].groupby(PK).size()
print(f'\nevaluable patient-months per analytic patient: median {pm_per_pat.median():.0f} '
      f'[IQR {pm_per_pat.quantile(.25):.0f}–{pm_per_pat.quantile(.75):.0f}]')

# 5. Table 1
section('5. TABLE 1')
with open(MAPPING_FILE) as f:
    mapping = json.load(f)

def patient_level(df):
    """Return one row per patient with an ever-infected flag."""
    # Static variables are constant within a patient, so the first row is used.
    ever = df.groupby(PK)[T].apply(lambda s: bool((s == 1).any()))
    pat = df.sort_values([PK, TS]).drop_duplicates(subset=PK, keep='first').set_index(PK)
    pat['ever_infected'] = ever.reindex(pat.index)
    return pat

# Every Table 1 variable must be constant within a patient.
nonconst = {v: int((df_all.groupby(PK)[v].nunique(dropna=False) > 1).sum()) for v in CONT_VARS + CAT_VARS}
print('patients with a within-patient change in a Table 1 variable (all must be 0):')
for v, n in nonconst.items():
    print(f'  {v:<40} {n}')
summary['table1_nonconstant_within_patient'] = nonconst

def fmt_cont(s):
    """Format a continuous variable as median [IQR]."""
    s = s.dropna()
    if len(s) == 0:
        return '—'
    q1, med, q3 = s.quantile([0.25, 0.5, 0.75])
    return f'{med:.1f} [{q1:.1f}–{q3:.1f}]'

def fmt_cat(s, var):
    """Return {label: (n, %)} for a categorical variable, with missing values last."""
    n_total = len(s)
    miss = s.isna() | (s == MISSING_CODE)
    out = {}
    for k, n in s[~miss].value_counts().sort_index().items():
        k = int(k)
        if var in BINARY_LABELS:
            label = BINARY_LABELS[var].get(k, str(k))
        else:
            label = mapping.get(var, {}).get(str(k), str(k))
        out[label] = (int(n), 100 * n / n_total)
    if miss.sum():
        out['Missing'] = (int(miss.sum()), 100 * miss.sum() / n_total)
    return out

def build_table(pat):
    """Return Table 1 for all patients and by infection status."""
    groups = [('Overall', pat),
              ('Never-infected', pat[~pat['ever_infected']]),
              ('Ever-infected', pat[pat['ever_infected']])]
    rows = [{'Variable': 'n', **{g: str(len(d)) for g, d in groups}}]
    for var in CONT_VARS:
        rows.append({'Variable': f'{var}, median [IQR]', **{g: fmt_cont(d[var]) for g, d in groups}})
    for var in CAT_VARS:
        rows.append({'Variable': f'{var}, n (%)', **{g: '' for g, _ in groups}})
        per = {g: fmt_cat(d[var], var) for g, d in groups}
        labels = sorted(set().union(*[set(p) for p in per.values()]))
        if 'Missing' in labels:
            labels.remove('Missing'); labels.append('Missing')
        for lbl in labels:
            row = {'Variable': f'   {lbl}'}
            for g, _ in groups:
                n, pct = per[g].get(lbl, (0, 0.0))
                row[g] = f'{n} ({pct:.1f}%)'
            rows.append(row)
    return pd.DataFrame(rows)

for tag, df in [('analytic', an), ('all_patients', df_all)]:
    pat = patient_level(df)
    tbl = build_table(pat)
    tbl.to_csv(f'table1_{tag}.csv', index=False)
    n_ever = int(pat['ever_infected'].sum())
    n_f = int((pat['Patient Sex'] == 1).sum()) if 'Patient Sex' in pat else None
    print(f'\n--- Table 1, {tag}: n = {len(pat)}, ever-infected = {n_ever} ({100 * n_ever / len(pat):.1f}%) ---')
    print(tbl.to_string(index=False))
    summary[f'table1_{tag}'] = dict(n=len(pat), ever_infected=n_ever,
                                    ever_infected_pct=round(100 * n_ever / len(pat), 1))

# Share of women among patients with and without infection
sex_map = {v: int(k) for k, v in mapping.get('Patient Sex', {}).items()}
if 'Female' in sex_map:
    pat = patient_level(an)
    fem = pat['Patient Sex'] == sex_map['Female']
    print(f'\nanalytic cohort: women = {100 * fem.mean():.1f}% of patients, '
          f'{100 * fem[pat["ever_infected"]].mean():.1f}% of the ever-infected, '
          f'{100 * fem[~pat["ever_infected"]].mean():.1f}% of the never-infected')
    summary['women_pct_cohort'] = round(100 * fem.mean(), 1)
    summary['women_pct_ever_infected'] = round(100 * fem[pat['ever_infected']].mean(), 1)

with open('cohort_summary.json', 'w') as f:
    json.dump(summary, f, indent=2)
print('\nSaved: cohort_summary.txt, cohort_summary.json, table1_analytic.csv, table1_all_patients.csv')

# 6. Supplementary Table 8: baseline characteristics by split
section('6. SUPPLEMENTARY TABLE 8 (analytic cohort, by split)')
T1_CONT = CONT_VARS
T1_CAT = ['Patient Sex', 'Dialysis Type (Pre-Tx)', 'Donor Type',
          'Delayed graft function', 'Procedure provider']

pat = patient_level(an)
pat['split'] = an.drop_duplicates(PK).set_index(PK)['split'].reindex(pat.index)
groups = [('Training', pat[pat['split'] == 'train']),
          ('Validation', pat[pat['split'] == 'validation']),
          ('Test', pat[pat['split'] == 'test'])]

lines = ['Variable|Training|Validation|Test',
         'Patients, n|' + '|'.join(f'{len(d):,}' for _, d in groups)]
for var in T1_CONT:
    lines.append(f'{var}|' + '|'.join(fmt_cont(d[var]) for _, d in groups))
for var in T1_CAT:
    lines.append(f'{var}|||')
    per = {g: fmt_cat(d[var], var) for g, d in groups}
    labels = sorted(set().union(*[set(p) for p in per.values()]))
    if 'Missing' in labels:
        labels.remove('Missing'); labels.append('Missing')
    for lbl in labels:
        lines.append(f'{lbl}|' + '|'.join(
            f'{per[g].get(lbl, (0, 0.0))[0]:,} ({per[g].get(lbl, (0, 0.0))[1]:.1f}%)' for g, _ in groups))
lines.append('Patients with ≥1 bacterial infection during follow-up|' + '|'.join(
    f'{int(d["ever_infected"].sum()):,} ({100 * d["ever_infected"].mean():.1f}%)' for _, d in groups))

print('\n'.join(lines))
with open('supp_table8.txt', 'w') as f:
    f.write('\n'.join(lines))