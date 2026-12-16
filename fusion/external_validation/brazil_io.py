"""Loading and parsing of the HCFMB export.

The export has one row per visit: time_step is the visit index and obs_end_days the day of the visit
after transplantation (row 0 = transplantation day, pre-transplant fields only).
Step 03 converts it to the 30-day patient-month grid of the STCS.
"""

import re
import numpy as np
import pandas as pd

from ev_config import BRAZIL_WIDE_CSV, BRAZIL_AGENTS_CSV, WINDOW_DAYS, MIN_FOLLOWUP_DAYS


def load_visits() -> pd.DataFrame:
    df = pd.read_csv(BRAZIL_WIDE_CSV, low_memory=False)
    df = df.sort_values(['patientkey', 'time_step']).reset_index(drop=True)
    ids = df['patientkey'].str.extract(r'pt_(\d+)_tx_(\d+)')
    df['person_id'] = ids[0]
    df['tx_id'] = ids[1]
    return df


def eligible(v: pd.DataFrame) -> pd.Series:
    """STCS eligibility applied to HCFMB, one bool per patientkey.

    Adults (>= 18 years at transplantation), kidney only, follow-up > 30 days, and one transplant per
    person: the lowest tx_id, as the export has no transplant dates."""
    first = v.groupby('patientkey').first()
    fu = v.groupby('patientkey')['obs_end_days'].max()
    ok = ((first['patient_age_at_transplant_years'] >= 18) & (first['organ'] == 'Rim')
          & (fu > MIN_FOLLOWUP_DAYS))
    first_tx = (first.assign(t=first['tx_id'].astype(int)).sort_values('t')
                .groupby('person_id').head(1).index)
    return ok & first.index.isin(first_tx)


def load_split() -> pd.DataFrame:
    """Patient roles from step 05: one row per eligible transplant, role 'test', 'development' or 'excluded'."""
    from ev_config import OUT_DIR
    return pd.read_csv(OUT_DIR / '05_split' / 'split.csv')


def patients(role: str) -> set:
    """Set of patientkeys with a given role ('test', 'development', 'excluded')."""
    s = load_split()
    return set(s.loc[s['role'] == role, 'patientkey'])


def dev_inner_split() -> pd.DataFrame:
    """Development patients: 'fit' (training, 80%) or 'inner_val' (validation, 20%), stratified by
    infection during follow-up. Used by every step that trains on HCFMB."""
    from sklearn.model_selection import train_test_split
    from ev_config import DEV_INNER_VAL, DEV_INNER_SEED
    d = load_split()
    d = d[d['role'] == 'development'].sort_values('patientkey').reset_index(drop=True)
    fit, val = train_test_split(d['patientkey'], test_size=DEV_INNER_VAL, random_state=DEV_INNER_SEED,
                                stratify=(d['any_infection'] > 0).astype(int))
    d['inner'] = np.where(d['patientkey'].isin(set(val)), 'inner_val', 'fit')
    return d[['patientkey', 'inner', 'any_infection']]


def load_agent_types() -> dict:
    """agent name -> type (Bacteria, Virus, Fungus, Parasite, Protozoa, Undetermined)."""
    a = pd.read_csv(BRAZIL_AGENTS_CSV)
    a['type'] = a['type'].fillna('Undetermined')
    return dict(zip(a['agent'], a['type']))


def split_agents(x) -> list:
    """'A | B' -> ['A', 'B']; NaN -> []."""
    if pd.isna(x):
        return []
    return [s.strip() for s in re.split(r'\|', str(x)) if s.strip()]


def add_agent_flags(df: pd.DataFrame, agent_types: dict) -> pd.DataFrame:
    """Per visit: list of agents and one flag per agent type."""
    df = df.copy()
    df['agents'] = df['inf_infection_agents'].map(split_agents)
    unknown = sorted({a for lst in df['agents'] for a in lst if a not in agent_types})
    if unknown:
        raise KeyError(f'agents missing from infections.csv: {unknown}')
    for t in ['Bacteria', 'Virus', 'Fungus', 'Parasite', 'Protozoa', 'Undetermined']:
        df[f'agent_{t}'] = df['agents'].map(lambda l, t=t: int(any(agent_types[a] == t for a in l)))
    return df


def window_index(days: pd.Series) -> pd.Series:
    """STCS windows: n=0 covers (-30, 0], n covers (30(n-1), 30n]."""
    d = days.astype(float)
    return np.where(d <= 0, 0, np.ceil(d / WINDOW_DAYS)).astype(int)


def parse_bp(s: pd.Series) -> pd.DataFrame:
    """'120/80' -> systolic 120, diastolic 80."""
    m = s.astype('string').str.extract(r'^\s*(\d{2,3})\s*/\s*(\d{2,3})\s*$')
    return pd.DataFrame({'sys': pd.to_numeric(m[0], errors='coerce'),
                         'dia': pd.to_numeric(m[1], errors='coerce')}, index=s.index)