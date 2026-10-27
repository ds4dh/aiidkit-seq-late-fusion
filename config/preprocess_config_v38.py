"""Preprocessing settings for the pathogen-specific models (feature set v3.8)."""

from config.features_v38 import (
    V38_DYN_CONT_SPARSE,
    V38_INFGRP_LAST,
    V38_STATIC_NOMINAL,
    V38_STATIC_ORDINAL,
)

# Paths and outputs

FEATURES_VERSION = 'v3.8'

# Feature set read from the raw files.
FULL_FEATURE_KEY = 'all'

# Feature set used by the models.
SELECTED_FEATURE_KEY = 'selected'

BASE_PATH  = 'local/v3.8/time_step_030d/'
OUTPUT_DIR = BASE_PATH + 'processed_cleaned/'

RAW_FILES = {
    'train':      'train_grp.parquet',
    'validation': 'validation_grp.parquet',
    'test':       'test_grp.parquet',
}

# Follow-up is limited to 120 windows of 30 days (3,600 days).
MAX_FOLLOWUP_YEARS = 10

CLEANED_SUFFIX  = 'cleaned'
POSTONLY_SUFFIX = 'postonly'

# Also write CSV copies, with a dtype map to restore column types.
ALSO_WRITE_CSV = True

# If True, also write files without the pre-transplant window (t=0).
WRITE_POSTONLY = False

# Missing-value codes

RAW_MISSING_SENTINEL = -9999

# Marks a missing or not applicable value in static categorical predictors.
STATIC_MISSING_CODE = -1


# Preprocessing rules

FEATURES_TO_DROP = []

# Not carried forward from the pre-transplant window, which reflects dialysis and not graft function.
PRETX_FFILL_BLOCK = [
    'Idx_eGFR (mL/min/1.73m²)_Last30d_last',
    'Idx_eGFR (mL/min/1.73m²)_Last30d_mean',
    'Idx_eGFR (mL/min/1.73m²)_Last30d_min',
    'Lab_Creatinine (µmol/l)_Last30d_mean',
    'OrganLab_Proteinuria (mg/mmol)_Last30d_mean',
]

# Pre-transplant values used as static predictors (source column -> new column).
PRETX_STATIC_SOURCES = {
    'Lab_Creatinine (µmol/l)_Last30d_mean': 'pretx_creatinine',
}

# Nominal static predictors keep -1 as an explicit missing level.
CATEGORICAL_USE_MISSING_CODE = list(V38_STATIC_NOMINAL)

# Ordinal static predictors: -1 is set to missing, flagged, and imputed with the training median.
ORDINAL_STATIC_FEATURES = list(V38_STATIC_ORDINAL)

# Predictors transformed with log1p.
LOG_TRANSFORM_FEATURES = [
    'Vir_BKV (copies/ml)_Last30d_max',
    'OrganLab_Proteinuria (mg/mmol)_Last30d_mean',
    'Vital_Transplant age (days)_Current',
]

# Sparse predictors get a `_monitored` indicator and a `_dt` time-since-last-measurement channel.
# Both are computed before imputation.
ADD_MISSINGNESS_INDICATOR = list(V38_DYN_CONT_SPARSE)
ADD_TIME_SINCE_LAST = list(V38_DYN_CONT_SPARSE) + list(V38_INFGRP_LAST)

# For these binary predictors, `_dt` counts windows since the last event (value 1).
# `_dt` is 0 in the window of the event and log1p(t+1) if no event occurred.
EVENT_DT_FEATURES = list(V38_INFGRP_LAST)

# Static predictors recorded per window. Each is replaced with the patient's earliest value.
STABILIZE_STATIC_FEATURES = [
    'Immu_cm_b',
    'Immu_cm_t',
]


# Physiologically plausible ranges. Values outside are set to missing and imputed.

PLAUSIBLE_RANGES_DYNAMIC = {
    'Hosp_days_Last30d':                                {'min': 0,   'max': 30},
    'Idx_eGFR (mL/min/1.73m²)_Last30d_last':            {'min': 0,   'max': 150},
    'Idx_eGFR (mL/min/1.73m²)_Last30d_mean':            {'min': 0,   'max': 150},
    'Idx_eGFR (mL/min/1.73m²)_Last30d_min':             {'min': 0,   'max': 150},
    'Immu_MaxDSA_Last30d':                              {'min': 0,   'max': 25000},
    'Lab_Creatinine (µmol/l)_Last30d_mean':             {'min': 20,  'max': 2000},
    'Lab_Glucose (mmol/l)_Last30d_mean':                {'min': 1,   'max': 40},
    'Lab_Glycated hemoglobin (HbA1c) (%)_Last30d_mean': {'min': 3,   'max': 20},
    'Lab_HDL cholesterol (mmol/l)_Last30d_mean':        {'min': 0.2, 'max': 6},
    'Lab_LDL cholesterol (mmol/l)_Last30d_mean':        {'min': 0,   'max': 12},
    'Lab_Total cholesterol (mmol/l)_Last30d_mean':      {'min': 1.5, 'max': 15},
    'OrganLab_Proteinuria (mg/mmol)_Last30d_mean':      {'min': 0,   'max': 2000},
    'Vir_BKV (copies/ml)_Last30d_max':                  {'min': 0,   'max': None},
    'Vital_Patient BMI (kg/m²)_Last30d_mean':           {'min': 12,  'max': 70},
    'Vital_Patient age (years)_Current':                {'min': 18,  'max': 100},
    'Vital_Patient diastolic BP (mmHg)_Last30d_mean':   {'min': 30,  'max': 140},
    'Vital_Patient height (cm)_Last30d_mean':           {'min': 130, 'max': 220},
    'Vital_Patient systolic BP (mmHg)_Last30d_mean':    {'min': 60,  'max': 250},
    'Vital_Patient weight (kg)_Last30d_mean':           {'min': 30,  'max': 250},
    'Vital_Transplant age (days)_Current':              {'min': 0,   'max': 3700},
}

PLAUSIBLE_RANGES_STATIC = {
    'Patient Age at transplant (years)': {'min': 18,   'max': 100},
    'Donor Age at transplant (years)':   {'min': 0,    'max': 100},
    'Cold ischemia time (hours)':        {'min': 0,    'max': 60},
    'Asystolic ischemia':                {'min': 0,    'max': 120},
    'DGF duration (days)':               {'min': 0,    'max': 365},
    'Transplantation year':              {'min': 2000, 'max': 2030},
}


# Thresholds for the diagnostic scripts

DIAG_CAT_NAN_PCT_WARN              = 5.0
DIAG_CAT_MODE_PCT_WARN             = 60.0
DIAG_DYN_NAN_AFTER_FFILL_PCT_WARN  = 10.0
DIAG_CORR_DYN_CONT                 = 0.85
DIAG_CORR_DYN_BIN                  = 0.70
DIAG_NEAR_CONSTANT_PCT             = 99.5
DIAG_LOW_VAR_BIN_PCT               = 1.0
DIAG_LOW_VAR_CONT_CV               = 0.05
DIAG_NEAR_IDENTICAL_PCT            = 90.0


# Medication categories and their components, checked for redundancy by 03_run_diagnostics_cleaned

MEDCAT_GROUPS = {
    'MedCat_immunosuppression_Last30d': [
        'Med_CNI_Last30d', 'Med_Antimetabolite_Last30d',
        'Med_mTOR inhibitor_Last30d', 'Med_Steroids_Last30d',
    ],
    'MedCat_induction_Last30d': [
        'Med_Induction_Last30d',
    ],
    'MedCat_infection prophylaxis_Last30d': [
        'Med_Antibiotic prophylaxis_Last30d', 'Med_Antiviral prophylaxis_Last30d',
    ],
}