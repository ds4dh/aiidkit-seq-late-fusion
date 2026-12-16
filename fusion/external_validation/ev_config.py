"""Paths and shared constants of the external validation (HCFMB, Brazil).

The STCS feature lists, preprocessing rules, training code and trained models are imported or read,
never changed. Data paths are relative to the folder the scripts are run from (fusion/external_validation)
and can be set with environment variables:
    EV_BRAZIL_DIR   HCFMB export (HCFMB_Brazil_wide_table.csv, infections.csv)
    EV_STCS_DIR     STCS v3.7 time_step_030d folder (raw splits and processed_cleaned/)
    EV_STCS38_DIR   STCS v3.8 time_step_030d folder (pathogen-group models)
"""

import os
import sys
from pathlib import Path

# Repository layout
EV_DIR = Path(__file__).resolve().parent          # fusion/external_validation
FUSION_DIR = EV_DIR.parent                        # fusion
REPO_DIR = FUSION_DIR.parent

for p in (str(REPO_DIR), str(FUSION_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

# Data
BRAZIL_DIR = Path(os.environ.get('EV_BRAZIL_DIR', 'local/Brazil/HCFMB_Brazil_data-Fapesp-SNSF'))
STCS_DIR = Path(os.environ.get('EV_STCS_DIR', 'local/v3.7/time_step_030d'))
STCS38_DIR = Path(os.environ.get('EV_STCS38_DIR', 'local/v3.8/time_step_030d'))
PATHOGEN_GROUPS_PY = REPO_DIR / 'fusion_pathogens' / 'preprocess' / 'add_group_labels.py'

BRAZIL_WIDE_CSV = BRAZIL_DIR / 'HCFMB_Brazil_wide_table.csv'
BRAZIL_AGENTS_CSV = BRAZIL_DIR / 'infections.csv'

STCS_RAW = {s: STCS_DIR / f'{s}.parquet' for s in ('train', 'validation', 'test')}
STCS_CLEANED = {s: STCS_DIR / 'processed_cleaned' / f'{s}_cleaned.parquet'
                for s in ('train', 'validation', 'test')}

# Outputs
OUT_DIR = EV_DIR / 'outputs'


def out_dir(step: str) -> Path:
    """Output folder of a step, created if needed."""
    d = OUT_DIR / step
    d.mkdir(parents=True, exist_ok=True)
    return d


# Cohort and split
EXCLUDE_TRANSPLANTED_ELSEWHERE = True   # transplant and follow-up at HCFMB, as in the STCS
TEST_FRACTION = 0.30
SPLIT_SEED = 20261119

# Training on HCFMB: development patients split into training (80%) and validation (20%)
DEV_INNER_VAL = 0.20
DEV_INNER_SEED = 20261122
MIN_SENS = 0.80                         # operating point: most specific threshold with sensitivity >= 0.80

# Predictions of the published model (step 07), read by later steps
PRED_07 = {
    'stcs_published': 'predictions_STCS_published.csv',
    'hcfmb_primary': 'predictions_A1_test.csv',
    'hcfmb_cohort': 'predictions_A1_cohort.csv',
}

# Study constants, as in the STCS pipeline
WINDOW_DAYS = 30
MAX_FOLLOWUP_DAYS = 10 * 360
MIN_FOLLOWUP_DAYS = 30
TARGET_COL = 'label_infection_bacteria_0030d'

# STCS test set, for comparison
STCS_REF = {
    'n_patients_total': 3259,
    'test_patients': 491,
    'test_patient_months': 43977,
    'test_positive_rate': 0.0185,
    'pct_patients_any_bacterial_infection': 60.5,
}