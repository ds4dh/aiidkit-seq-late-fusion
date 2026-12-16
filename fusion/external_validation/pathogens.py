"""HCFMB bacteria mapped to STCS pathogen names and to the groups of fusion_pathogens."""

import importlib.util

import numpy as np

from ev_config import PATHOGEN_GROUPS_PY, WINDOW_DAYS

# HCFMB bacterium -> STCS pathogen name (species token of species_next_30d)
AGENT_TO_STCS = {
    'Escherichia coli': 'B:E. coli',
    'Klebsiella spp.': 'B:Klebsiella sp',
    'Enterobacter spp.': 'B:Enterobacter',
    'Proteus mirabilis': 'B:Other enterobacteria',          # Enterobacterales; no own STCS name
    'Pseudomonas aeruginosa': 'B:Pseudomonas aeruginosa',
    'Acinetobacter spp.': 'B:Acinetobacter',
    'Moraxella catarrhalis': 'B:Other non-enteric GN bacteria',
    'Coagulase-negative staphylococci': 'B:St. coagulase negative',
    'Staphylococcus aureus': 'B:Staph aureus',
    'Enterococcus spp.': 'B:Enterococcus',
    'Streptococcus pneumoniae': 'B:Pneumococcus',
    'Listeria monocytogenes': 'B:Other GP bacteria',
    'Clostridium difficile': 'B:Clostridium sp',
    'Mycobacterium tuberculosis': 'B:M. tuberculosis group',
    'Nocardia spp.': 'B:Nocardia',
    'Haemophilus influenzae': 'B:Haemophilus influenzae',
    'Treponema pallidum': 'B:Other bacteria',
    'Leptospira spp.': 'B:Other bacteria',
    'Mycoplasma pneumoniae': 'B:Other bacteria',
    'Chlamydia trachomatis': 'B:Other bacteria',
}


def _load_groups():
    spec = importlib.util.spec_from_file_location('pathogen_groups', PATHOGEN_GROUPS_PY)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.GROUPS


GROUPS = _load_groups()
TOKEN_TO_GROUP = {t: g for g, members in GROUPS.items() for t in members if t.startswith('B:')}
AGENT_TO_GROUP = {a: TOKEN_TO_GROUP.get(t) for a, t in AGENT_TO_STCS.items()}
MODELLED_GROUPS = ['enterobacterales', 'gn_nonfermenters', 'gram_positive', 'clostridium']


def check_complete(agent_types: dict):
    missing = sorted({a for a, t in agent_types.items() if t == 'Bacteria'} - set(AGENT_TO_STCS))
    if missing:
        raise KeyError(f'bacteria without an STCS mapping: {missing}')


def episode_starts(v, agent_types, gap):
    """One row per new bacterial episode, same rule as the label of step 03 (same pathogen not
    recorded in the previous `gap` days): patientkey, agent, group, day, and the label row it
    makes positive (time_step = window of the episode - 1)."""
    ex = v[['patientkey', 'obs_end_days', 'agents']].explode('agents').dropna()
    ex = ex[ex['agents'].map(agent_types) == 'Bacteria'].sort_values(['patientkey', 'agents', 'obs_end_days'])
    prev = ex.groupby(['patientkey', 'agents'])['obs_end_days'].shift()
    st = ex[prev.isna() | ((ex['obs_end_days'] - prev) > gap)]
    st = st[st['obs_end_days'] > 0].rename(columns={'agents': 'agent', 'obs_end_days': 'day'})
    st['group'] = st['agent'].map(AGENT_TO_GROUP)
    st['time_step'] = np.ceil(st['day'] / WINDOW_DAYS).astype(int) - 1
    return st[['patientkey', 'agent', 'group', 'day', 'time_step']]