"""Step 03: HCFMB visits converted to STCS patient-months (raw format, before cleaning).

Patient-month n covers days (30(n-1), 30n]; n = 0 is the 30 days before transplantation.
Label of month n: a new bacterial episode (same agent not recorded in the previous 30 days) starts in
month n + 1; -100 if month n + 1 ends after the last visit, unless an episode was recorded before it.
Predictors are recoded to the STCS definitions (crosswalk.py); those not exported are left missing.
"""

import json

import numpy as np
import pandas as pd

from ev_config import out_dir, STCS_RAW, TARGET_COL, WINDOW_DAYS
from brazil_io import (load_visits, load_agent_types, add_agent_flags, window_index,
                       parse_bp, eligible)
from config import features_v37 as F37

OUT = out_dir('03_schema')

EPISODE_GAP_DAYS = 30

# Code maps (STCS codes from categorical_mappings.json)
SEX = {'M': 1, 'F': 0}
BLOOD = {'O': 0, 'A': 1, 'AB': 2, 'B': 3}
ETHNICITY = {'BRANCA': 2, 'NEGRA': 0, 'AMARELA': 1, 'PARDA': 3}        # anything else -> -1
DONOR_TYPE = {'Falecido': 0, 'Vivo': 2}
CAUSE_OF_DEATH = {'TCE': 3, 'OTHER_TRAUMA': 3, 'HSA': 2, 'HEMORRHAGIC_STROKE': 2,
                  'ISCHEMIC_STROKE': 1, 'CEREBROVASCULAR_UNSPECIFIED': 1,
                  'HYPOXIC_ANOXIC_INJURY': 0, 'OTHER': 5, 'OTHER_NEUROLOGIC': 5}
DIALYSIS = {'FISTULA_ARTERIOVENOSA': 0, 'CATETER_VENOSO_CENTRAL': 0, 'CATETER_TENCKHOFF': 1}

DRUG_CLASS = {   # lower-case drug name -> STCS medication column
    'tacrolimo': 'Med_CNI_Last30d', 'tacrolimus': 'Med_CNI_Last30d',
    'ciclosporina': 'Med_CNI_Last30d',
    'micofenolato sodico': 'Med_Antimetabolite_Last30d', 'micofenolato mofetil': 'Med_Antimetabolite_Last30d',
    'micofenolato': 'Med_Antimetabolite_Last30d', 'azatioprina': 'Med_Antimetabolite_Last30d',
    'sirolimo': 'Med_mTOR inhibitor_Last30d', 'sirolimus': 'Med_mTOR inhibitor_Last30d',
    'everolimo': 'Med_mTOR inhibitor_Last30d', 'everolimus': 'Med_mTOR inhibitor_Last30d',
    'prednisona': 'Med_Steroids_Last30d', 'metilprednisolona': 'Med_Steroids_Last30d',
    'hidrocortisona': 'Med_Steroids_Last30d',
}
INDUCTION_DRUGS = {'timoglobulina', 'basiliximab'}
IS_CLASSES = ['Med_CNI_Last30d', 'Med_Antimetabolite_Last30d', 'Med_mTOR inhibitor_Last30d',
              'Med_Steroids_Last30d']
VISIT_DRUG_COLS = ['med_immunosuppressant_1', 'med_immunosuppressant_2', 'med_immunosuppressant_3']
INFECTION_FEATURES = {'Bacteria': 'Inf_Bacteria_Last30d', 'Virus': 'Inf_Virus_Last30d',
                      'Fungus': 'Inf_Fungi_Last30d', 'Undetermined': 'Inf_Unknown_Last30d'}

EGFR = 'Idx_eGFR (mL/min/1.73m²)_Last30d'
VISIT_TO_DYN = {   # visit-level column -> (STCS column, aggregation)
    'idx_egfr_ml_min_1_73m2': [(f'{EGFR}_mean', 'mean'), (f'{EGFR}_last', 'last'), (f'{EGFR}_min', 'min')],
    'lab_creatinine_umol_l': [('Lab_Creatinine (µmol/l)_Last30d_mean', 'mean')],
    'lab_glucose_mmol_l': [('Lab_Glucose (mmol/l)_Last30d_mean', 'mean')],
    'vital_patient_bmi_kg_m2': [('Vital_Patient BMI (kg/m²)_Last30d_mean', 'mean')],
    'vital_patient_weight_kg': [('Vital_Patient weight (kg)_Last30d_mean', 'mean')],
    'height_cm': [('Vital_Patient height (cm)_Last30d_mean', 'mean')],
    'bp_sys': [('Vital_Patient systolic BP (mmHg)_Last30d_mean', 'mean')],
    'bp_dia': [('Vital_Patient diastolic BP (mmHg)_Last30d_mean', 'mean')],
}


# Static

def _blood(x):
    if pd.isna(x):
        return np.nan
    return BLOOD.get(str(x).replace('+', '').replace('-', '').strip(), np.nan)


def _count(x):
    if pd.isna(x):
        return np.nan
    s = str(x).strip()
    return 11.0 if s.startswith('>') else pd.to_numeric(s, errors='coerce')


def build_static(v: pd.DataFrame) -> pd.DataFrame:
    f = v.groupby('patientkey').first()
    s = pd.DataFrame(index=f.index)
    female = f['patient_sex'] == 'F'

    # binary
    s['Patient Sex'] = f['patient_sex'].map(SEX)
    preg = pd.Series(np.nan, index=f.index)
    preg[~female] = 0
    preg[female & (f['pregnancy_count_pre_tx'] > 0)] = 1
    preg[female & (f['pregnancy_count_pre_tx'] == 0)] = 0
    s['Previous pregnancy'] = preg
    s['Previous transfusion'] = (f['previous_transfusion_source_value'].map(_count) > 0).astype(float)
    s.loc[f['previous_transfusion_source_value'].isna(), 'Previous transfusion'] = np.nan

    # nominal
    s['Patient Blood group'] = f['patient_blood_group'].map(_blood)
    s['Patient Ethnicity'] = f['patient_ethnicity'].map(ETHNICITY).fillna(-1)
    s['Donor Type'] = f['donor_type'].map(DONOR_TYPE)
    living = s['Donor Type'] == 2
    s['Donor Cause of death'] = f['donor_cause_of_death_class'].map(CAUSE_OF_DEATH).fillna(-1)
    s.loc[living, 'Donor Cause of death'] = -1
    s['Dialysis Type (Pre-Tx)'] = f['dialysis_access_pre_tx'].map(DIALYSIS).fillna(-1)
    s['Re-transplant'] = f['re_transplant'].astype(float)

    # continuous / ordinal
    s['Patient Age at transplant (years)'] = f['patient_age_at_transplant_years'].astype(float)
    s['Donor Age at transplant (years)'] = f['deceased_donor_age_years'].where(~living)
    s['Cold ischemia time (hours)'] = (f['cold_ischemia_time_hours_component']
                                       + f['cold_ischemia_time_minutes_component'].fillna(0) / 60)
    s['Patient Previous transplant count (any organ)'] = f['patient_previous_transplant_count_any_organ'].astype(float)
    s['Previous transplant count (kidney)'] = s['Patient Previous transplant count (any organ)']
    hla = f['mismatch_hla_sum_source_scale']
    for c in ['Mismatch HLA-A', 'Mismatch HLA-B', 'Mismatch HLA-DRB1']:
        s[c] = np.where(hla == 0, 0.0, np.where(hla == 6, 2.0, np.nan))
    return s


# Visit-level preparation

def prepare_visits(v: pd.DataFrame, types: dict) -> pd.DataFrame:
    v = add_agent_flags(v, types)
    v['n'] = window_index(v['obs_end_days'])
    bp = parse_bp(v['vital_blood_pressure_source_value'])
    v['bp_sys'], v['bp_dia'] = bp['sys'], bp['dia']
    v['height_cm'] = 100 * np.sqrt(v['vital_patient_weight_kg'] / v['vital_patient_bmi_kg_m2'])
    return v


def exact_age_at_tx(v: pd.DataFrame) -> pd.Series:
    est = v['vital_patient_age_years_current'] - v['obs_end_days'] / 365.25
    exact = est.groupby(v['patientkey']).median()
    first = v.groupby('patientkey')['patient_age_at_transplant_years'].first()
    return exact.reindex(first.index).fillna(first + 0.5)


def build_grid(v: pd.DataFrame) -> pd.DataFrame:
    last = v.groupby('patientkey')['obs_end_days'].max()
    parts = [pd.DataFrame({'patientkey': pk, 'time_step': np.arange(int(L // WINDOW_DAYS) + 1)})
             for pk, L in last.items()]
    g = pd.concat(parts, ignore_index=True)
    g['obs_end_days'] = g['time_step'] * WINDOW_DAYS
    g['L'] = g['patientkey'].map(last)
    return g


def dynamic_continuous(v: pd.DataFrame, g: pd.DataFrame) -> pd.DataFrame:
    out = g[['patientkey', 'time_step']].copy()
    grp = v.sort_values(['patientkey', 'obs_end_days']).groupby(['patientkey', 'n'])
    for src, targets in VISIT_TO_DYN.items():
        for col, how in targets:
            agg = getattr(grp[src], how)() if how != 'last' else grp[src].agg(
                lambda s: s.dropna().iloc[-1] if s.notna().any() else np.nan)
            out = out.merge(agg.rename(col).reset_index().rename(columns={'n': 'time_step'}),
                            on=['patientkey', 'time_step'], how='left')
    age0 = exact_age_at_tx(v)
    out['Vital_Patient age (years)_Current'] = out['patientkey'].map(age0) + g['obs_end_days'] / 365.25
    out['Vital_Transplant age (days)_Current'] = g['obs_end_days'].astype(float)
    return out


def infection_history(v: pd.DataFrame, g: pd.DataFrame) -> pd.DataFrame:
    flags = {f'agent_{t}': col for t, col in INFECTION_FEATURES.items()}
    w = v.groupby(['patientkey', 'n'])[list(flags)].max().rename(columns=flags)
    w = w.reset_index().rename(columns={'n': 'time_step'})
    out = g[['patientkey', 'time_step']].merge(w, on=['patientkey', 'time_step'], how='left')
    return out.fillna({c: 0 for c in flags.values()})


def _classes(drugs) -> set:
    return {DRUG_CLASS[d] for d in drugs if d in DRUG_CLASS}


def medications(v: pd.DataFrame, g: pd.DataFrame):
    """Return (per-window medication flags, set of unmapped drug names)."""
    unmapped = set()
    first = v.groupby('patientkey').first()
    init = first['initial_immunosuppression_pre_tx'].map(lambda x: [d.lower() for d in json.loads(x)] if pd.notna(x) else [])
    for lst in init:
        unmapped |= {d for d in lst if d not in DRUG_CLASS and d not in INDUCTION_DRUGS}

    visit_sets = {}
    for pk, n, *drugs in v[['patientkey', 'n'] + VISIT_DRUG_COLS].itertuples(index=False):
        names = [str(d).strip().lower() for d in drugs if pd.notna(d)]
        if not names:
            continue                                   # no medication data at this visit
        unmapped |= {d for d in names if d not in DRUG_CLASS}
        visit_sets.setdefault(pk, []).append((n, _classes(names)))

    rows = []
    for pk, steps in g.groupby('patientkey')['time_step']:
        state = _classes(init.get(pk, []))           # initial maintenance regimen
        induction = bool(set(init.get(pk, [])) & INDUCTION_DRUGS)
        visits = visit_sets.get(pk, [])
        i = 0
        for n in steps:
            active = set(state)
            while i < len(visits) and visits[i][0] == n:
                active |= visits[i][1]
                state = visits[i][1]
                i += 1
            while i < len(visits) and visits[i][0] < n:   # safety: visits are sorted by n
                i += 1
            r = {'patientkey': pk, 'time_step': n}
            for c in IS_CLASSES:
                r[c] = int(c in active)
            r['MedCat_immunosuppression_Last30d'] = int(bool(active))
            ind = int(induction and n <= 1)
            r['Med_Induction_Last30d'] = ind
            r['MedCat_induction_Last30d'] = ind
            rows.append(r)
    return pd.DataFrame(rows), unmapped


def labels(v: pd.DataFrame, g: pd.DataFrame, types: dict) -> pd.Series:
    ex = v[['patientkey', 'obs_end_days', 'agents']].explode('agents').dropna()
    ex = ex[ex['agents'].map(types) == 'Bacteria']
    ex = ex.sort_values(['patientkey', 'agents', 'obs_end_days'])
    prev = ex.groupby(['patientkey', 'agents'])['obs_end_days'].shift()
    starts = ex.loc[prev.isna() | ((ex['obs_end_days'] - prev) > EPISODE_GAP_DAYS), ['patientkey', 'obs_end_days']]
    starts = starts[starts['obs_end_days'] > 0]
    by_pk = starts.groupby('patientkey')['obs_end_days'].apply(np.array).to_dict()

    lab = np.zeros(len(g), dtype=int)
    for i, (pk, d0, L) in enumerate(zip(g['patientkey'], g['obs_end_days'], g['L'])):
        lo, hi = d0, min(d0 + WINDOW_DAYS, L)
        days = by_pk.get(pk)
        if days is not None and ((days > lo) & (days <= hi)).any():
            lab[i] = 1
        elif d0 + WINDOW_DAYS > L:
            lab[i] = -100
    return pd.Series(lab, index=g.index, name=TARGET_COL)



def raw_columns():
    fl = F37.raw_feature_lists()
    return fl['meta'] + fl['static_cat'] + fl['static_cont'] + fl['dyn_bin'] + fl['dyn_cont']


def qc_table(br: pd.DataFrame, cols) -> pd.DataFrame:
    st = pd.read_parquet(STCS_RAW['test'])
    rows = []
    for c in cols:
        r = {'column': c}
        for name, d in [('stcs', st), ('brazil', br)]:
            x = pd.to_numeric(d[c], errors='coerce')
            r[f'{name}_pct_nonmissing'] = round(100 * x.notna().mean(), 1)
            r[f'{name}_mean'] = round(x.mean(), 3) if x.notna().any() else np.nan
            for t in (0, 1, 6):
                xt = x[d['time_step'] == t]
                r[f'{name}_mean_t{t}'] = round(xt.mean(), 3) if xt.notna().any() else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    types = load_agent_types()
    v_all = load_visits()
    elig = eligible(v_all)
    v = prepare_visits(v_all[v_all['patientkey'].isin(elig[elig].index)].copy(), types)

    g = build_grid(v)
    static = build_static(v)
    dyn = dynamic_continuous(v, g)
    inf = infection_history(v, g)
    med, unmapped = medications(v, g)
    if unmapped:
        raise KeyError(f'drug names without a class mapping: {sorted(unmapped)}')

    df = g[['patientkey', 'time_step', 'obs_end_days']].copy()
    df['patientid'] = df['patientkey'].str.extract(r'pt_(\d+)_')[0].astype('int64')
    df[TARGET_COL] = labels(v, g, types)
    df = df.join(static, on='patientkey')
    for part in (dyn, inf, med):
        df = df.merge(part, on=['patientkey', 'time_step'], how='left')

    cols = raw_columns()
    for c in cols:                                   # not exported: missing
        if c not in df.columns:
            df[c] = np.nan
    for c in ['Procedure provider', 'Serology CMV', 'Serology EBV', 'Serology HCV', 'Serology HIV',
              'Serology HSV', 'Serology Toxoplasmosis', 'Serology VZV', 'Etiology', 'Nephrectomy',
              'Donor Blood group', 'Donor Sex']:
        df[c] = -1                                   # STCS code for missing or not applicable
    df = df[cols].sort_values(['patientkey', 'time_step']).reset_index(drop=True)
    df.to_parquet(OUT / 'brazil_raw.parquet', index=False)

    # side tables
    f = v.groupby('patientkey').first()
    info = pd.DataFrame({
        'transplanted_elsewhere': f['transplant_performed_externally'],
        'ethnicity_raw': f['patient_ethnicity'],
        'donor_type_raw': f['donor_type'],
        'living_donor_flag_raw': f['living_donor'],
        'last_visit_day': v.groupby('patientkey')['obs_end_days'].max(),
    })
    info.to_csv(OUT / 'patient_info.csv')
    qc = qc_table(df, cols)
    qc.to_csv(OUT / 'qc_by_column.csv', index=False)

    lab = df[TARGET_COL]
    capped = df[df['obs_end_days'] <= 3600]
    with open(OUT / 'decisions.md', 'w') as fh:
        fh.write('# Step 03 — HCFMB in STCS raw format\n\n')
        fh.write(f'- transplants: {df.patientkey.nunique()}\n- rows: {len(df)} '
                 f'({len(capped)} within the 120-window cap)\n')
        fh.write(f'- labels (within cap): 1 = {(capped[TARGET_COL] == 1).sum()}, '
                 f'0 = {(capped[TARGET_COL] == 0).sum()}, -100 = {(capped[TARGET_COL] == -100).sum()}\n')
        fh.write(f'- positive rate among labelled rows (within cap): '
                 f'{capped[TARGET_COL].eq(1).sum() / capped[TARGET_COL].isin([0, 1]).sum():.4f}\n')
        fh.write(f'- censored rows per transplant (should be 1, as in STCS): '
                 f'{lab.eq(-100).groupby(df.patientkey).sum().value_counts().to_dict()}\n')
    print((OUT / 'decisions.md').read_text())


if __name__ == '__main__':
    main()