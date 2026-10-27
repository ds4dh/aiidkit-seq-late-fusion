"""Feature definitions for the pathogen-specific models (feature set v3.8).

Identical to v3.7, plus the pathogen-group labels and their history predictors.
'all' lists every column of the preprocessed files.
'selected' lists the columns used by the models.
"""

# First kidney transplant at pediatric age; the recorded transplant is a later one.
EXCLUDE_PATIENTS = {'pat000207', 'pat001503'}

# Static predictors

V38_STATIC_BINARY = [
    '24h Urine Collection',
    'ABO compatible',
    'Delayed graft function',
    'Donor Altruistic',
    'Donor KPD',
    'Immu_cm_b',
    'Immu_cm_t',
    'Patient Sex',
    'Previous pregnancy',
    'Previous transfusion',
]

# Ordinal predictors. The code -1 marks a missing value.
V38_STATIC_ORDINAL = [
    'Graft recovery score',
    'Mismatch HLA-A',
    'Mismatch HLA-B',
    'Mismatch HLA-DQB1',
    'Mismatch HLA-DRB1',
    'Patient Previous transplant count (any organ)',
    'Previous transplant count (kidney)',
]

V38_STATIC_CONT = [
    'Asystolic ischemia',
    'Cold ischemia time (hours)',
    'DGF duration (days)',
    'Donor Age at transplant (years)',
    'Patient Age at transplant (years)',
    'Transplantation year',
]

# Pre-transplant value, used as a static predictor.
V38_PRETX_STATIC = [
    'pretx_creatinine',
]

# Nominal predictors and their codes. The code -1 marks a missing or not applicable value.
V38_NOMINAL_LEVELS = {
    'Dialysis Type (Pre-Tx)':  [-1, 0, 1],
    'Donor Blood group':       [-1, 0, 1, 2, 3],
    'Donor Cause of death':    [-1, 0, 1, 2, 3, 4, 5, 6],
    'Donor Sex':               [-1, 0, 1],
    'Donor Type':              [-1, 0, 1, 2, 3],
    'Etiology':                [-1] + list(range(33)),
    'Nephrectomy':             [-1, 0, 1, 2, 3],
    'Patient Blood group':     [-1, 0, 1, 2, 3],
    'Patient Ethnicity':       [-1, 0, 1, 2, 3],
    'Procedure provider':      [-1, 0, 1, 2, 3, 4, 5],
    'Re-transplant':           [-1, 0, 1, 2],
    'Serology CMV':            [-1, 0, 1, 2, 3],
    'Serology EBV':            [-1, 0, 1, 2, 3],
    'Serology HCV':            [-1, 0, 1, 2, 3],
    'Serology HIV':            [-1, 0, 1, 2],
    'Serology HSV':            [-1, 0, 1, 2, 3],
    'Serology Toxoplasmosis':  [-1, 0, 1, 2, 3],
    'Serology VZV':            [-1, 0, 1, 2, 3],
}

V38_STATIC_NOMINAL = list(V38_NOMINAL_LEVELS.keys())


# Longitudinal predictors

# Measured at scheduled assessments only.
V38_DYN_CONT_SPARSE = [
    'Idx_eGFR (mL/min/1.73m²)_Last30d_mean',
    'Lab_Creatinine (µmol/l)_Last30d_mean',
    'Lab_Glucose (mmol/l)_Last30d_mean',
    'Lab_Glycated hemoglobin (HbA1c) (%)_Last30d_mean',
    'Lab_HDL cholesterol (mmol/l)_Last30d_mean',
    'Lab_LDL cholesterol (mmol/l)_Last30d_mean',
    'Lab_Total cholesterol (mmol/l)_Last30d_mean',
    'OrganLab_Proteinuria (mg/mmol)_Last30d_mean',
    'Vir_BKV (copies/ml)_Last30d_max',
    'Vital_Patient BMI (kg/m²)_Last30d_mean',
    'Vital_Patient diastolic BP (mmHg)_Last30d_mean',
    'Vital_Patient height (cm)_Last30d_mean',
    'Vital_Patient systolic BP (mmHg)_Last30d_mean',
    'Vital_Patient weight (kg)_Last30d_mean',
]

# Never missing.
V38_DYN_CONT_DENSE = [
    'Hosp_days_Last30d',
    'Vital_Patient age (years)_Current',
    'Vital_Transplant age (days)_Current',
]

# Present in the preprocessed files but not used by the models.
V38_DYN_CONT_EXTRA = [
    'Idx_eGFR (mL/min/1.73m²)_Last30d_last',
    'Idx_eGFR (mL/min/1.73m²)_Last30d_min',
    'Immu_MaxDSA_Last30d',
]

V38_DYN_BINARY = [
    'Comorb_Cardiovascular_Last30d',
    'Comorb_Malignancy_Last30d',
    'Hosp_inpatient_Last30d',
    'Immu_AntiHLA_Last30d',
    'Inf_Bacteria_Last30d',
    'Inf_Fungi_Last30d',
    'Inf_Unknown_Last30d',
    'Inf_Virus_Last30d',
    'MedCat_immunosuppression_Last30d',
    'MedCat_induction_Last30d',
    'MedCat_infection prophylaxis_Last30d',
    'MedCat_other_Last30d',
    'Med_Antibiotic prophylaxis_Last30d',
    'Med_Antibiotic treatment_Last30d',
    'Med_Antihypertensive_Last30d',
    'Med_Antimetabolite_Last30d',
    'Med_Antithrombotic_Last30d',
    'Med_Antiviral prophylaxis_Last30d',
    'Med_CNI_Last30d',
    'Med_Diabetes treatment_Last30d',
    'Med_Diuretic_Last30d',
    'Med_Induction_Last30d',
    'Med_Lipid lowering_Last30d',
    'Med_Other drugs_Last30d',
    'Med_Rejection treatment_Last30d',
    'Med_Steroids_Last30d',
    'Med_mTOR inhibitor_Last30d',
    'OrgEv_ATN_Last30d',
    'OrgEv_BKV nephropathy_Last30d',
    'OrgEv_CNI nephrotoxicity_Last30d',
    'OrgEv_Lymphocele_Last30d',
    'OrgEv_Obstruction_Last30d',
    'OrgEv_Tpx-related re-surgery_Last30d',
    'Rej_Biops proven rj_Last30d',
    'Rej_Clinically suspected rj_Last30d',
]

# Pathogen groups. Labels are created by add_group_labels.py.
BACTERIAL_GROUPS = ['enterobacterales', 'gn_nonfermenters', 'gram_positive', 'clostridium']
V38_GROUP_LABELS = [f'label_infection_grp_{g}_0030d' for g in BACTERIAL_GROUPS]

# 1 if an infection with the group began in the last 30 days; 0 at t=0.
V38_INFGRP_LAST = [f'InfGrp_{g}_Last30d' for g in BACTERIAL_GROUPS]

V38_META = [
    'patientkey',
    'patientid',
    'time_step',
    'obs_end_days',
    'label_infection_bacteria_0030d',
] + V38_GROUP_LABELS


# Derived column names

MONITORED_SUFFIX = '_monitored'
DT_SUFFIX = '_dt'
MISSING_SUFFIX = '_missing'

V38_MONITORED    = [c + MONITORED_SUFFIX for c in V38_DYN_CONT_SPARSE]
V38_DT           = [c + DT_SUFFIX        for c in V38_DYN_CONT_SPARSE + V38_INFGRP_LAST]
V38_ORDINAL_MISS = [c + MISSING_SUFFIX   for c in V38_STATIC_ORDINAL]


# Columns of the preprocessed files
ALL_STATIC_CAT  = V38_STATIC_BINARY + V38_ORDINAL_MISS + V38_STATIC_NOMINAL
ALL_STATIC_CONT = V38_STATIC_CONT + V38_STATIC_ORDINAL + V38_PRETX_STATIC
ALL_DYN_BINARY  = V38_DYN_BINARY + V38_MONITORED + V38_INFGRP_LAST
ALL_DYN_CONT    = V38_DYN_CONT_SPARSE + V38_DYN_CONT_DENSE + V38_DYN_CONT_EXTRA + V38_DT

# Columns read from the raw files
RAW_STATIC_CAT  = V38_STATIC_BINARY + V38_STATIC_NOMINAL
RAW_STATIC_CONT = V38_STATIC_CONT + V38_STATIC_ORDINAL
RAW_DYN_BINARY  = V38_DYN_BINARY + V38_INFGRP_LAST
RAW_DYN_CONT    = V38_DYN_CONT_SPARSE + V38_DYN_CONT_DENSE + V38_DYN_CONT_EXTRA


def raw_feature_lists():
    """Return the raw columns, grouped by predictor type."""
    return {
        'meta':        list(V38_META),
        'static_cat':  list(RAW_STATIC_CAT),
        'static_cont': list(RAW_STATIC_CONT),
        'dyn_bin':     list(RAW_DYN_BINARY),
        'dyn_cont':    list(RAW_DYN_CONT),
    }


def column_order():
    """Return the column order of the preprocessed files.

    Continuous longitudinal predictors come before binary ones.
    GenerativeGRU.compute_step_mse relies on this order.
    """
    return (list(V38_META) + ALL_STATIC_CAT + ALL_STATIC_CONT
            + ALL_DYN_CONT + ALL_DYN_BINARY)


def dtype_map():
    """Return the dtype of each column, for reading the CSV files."""
    dt = {'patientkey': 'str', 'patientid': 'int64', 'time_step': 'int64',
          'obs_end_days': 'int64', 'label_infection_bacteria_0030d': 'int64'}
    dt.update({c: 'int64' for c in V38_GROUP_LABELS})
    for c in ALL_STATIC_CAT + ALL_DYN_BINARY:
        dt[c] = 'int8'
    for c in ALL_STATIC_CONT + ALL_DYN_CONT:
        dt[c] = 'float64'
    return dt


load_dtypes = dtype_map


# Feature sets

V38_FEATURES = {
    'all': {
        'name': 'all',
        'need_calculation': False,
        'meta_cols':      list(V38_META),
        'static_cat':     list(ALL_STATIC_CAT),
        'static_cont':    list(ALL_STATIC_CONT),
        'dynamic_binary': list(ALL_DYN_BINARY),
        'dynamic_cont':   list(ALL_DYN_CONT),
    },
    'selected': {
        'name': 'selected',
        'need_calculation': False,
        'meta_cols': list(V38_META),
        'static_cat': [
            '24h Urine Collection',
            'ABO compatible',
            'Delayed graft function',
            'Donor Altruistic',
            'Donor KPD',
            'Immu_cm_b',
            'Immu_cm_t',
            'Patient Sex',
            'Previous pregnancy',
            'Previous transfusion',
            'Mismatch HLA-DQB1_missing',
            'Dialysis Type (Pre-Tx)',
            'Donor Blood group',
            'Donor Cause of death',
            'Donor Sex',
            'Donor Type',
            'Etiology',
            'Nephrectomy',
            'Patient Blood group',
            'Patient Ethnicity',
            'Procedure provider',
            'Re-transplant',
            'Serology CMV',
            'Serology EBV',
            'Serology HCV',
            'Serology HIV',
            'Serology HSV',
            'Serology Toxoplasmosis',
            'Serology VZV',
        ],
        'static_cont': [
            'Asystolic ischemia',
            'Cold ischemia time (hours)',
            'DGF duration (days)',
            'Donor Age at transplant (years)',
            'Patient Age at transplant (years)',
            'Transplantation year',
            'Graft recovery score',
            'Mismatch HLA-A',
            'Mismatch HLA-B',
            'Mismatch HLA-DQB1',
            'Mismatch HLA-DRB1',
            'Patient Previous transplant count (any organ)',
            'Previous transplant count (kidney)',
            'pretx_creatinine',
        ],
        'dynamic_binary': [
            'Comorb_Cardiovascular_Last30d',
            'Comorb_Malignancy_Last30d',
            'Hosp_inpatient_Last30d',
            'Immu_AntiHLA_Last30d',
            'Inf_Bacteria_Last30d',
            'Inf_Fungi_Last30d',
            'Inf_Unknown_Last30d',
            'Inf_Virus_Last30d',
            'MedCat_immunosuppression_Last30d',
            'MedCat_induction_Last30d',
            'MedCat_infection prophylaxis_Last30d',
            'MedCat_other_Last30d',
            'Med_Antibiotic prophylaxis_Last30d',
            'Med_Antibiotic treatment_Last30d',
            'Med_Antihypertensive_Last30d',
            'Med_Antimetabolite_Last30d',
            'Med_Antithrombotic_Last30d',
            'Med_Antiviral prophylaxis_Last30d',
            'Med_CNI_Last30d',
            'Med_Diabetes treatment_Last30d',
            'Med_Diuretic_Last30d',
            'Med_Induction_Last30d',
            'Med_Lipid lowering_Last30d',
            'Med_Other drugs_Last30d',
            'Med_Rejection treatment_Last30d',
            'Med_Steroids_Last30d',
            'Med_mTOR inhibitor_Last30d',
            'OrgEv_ATN_Last30d',
            'OrgEv_BKV nephropathy_Last30d',
            'OrgEv_CNI nephrotoxicity_Last30d',
            'OrgEv_Lymphocele_Last30d',
            'OrgEv_Tpx-related re-surgery_Last30d',
            'Rej_Biops proven rj_Last30d',
            'InfGrp_enterobacterales_Last30d',
            'InfGrp_gn_nonfermenters_Last30d',
            'InfGrp_gram_positive_Last30d',
            'InfGrp_clostridium_Last30d',
        ],
        'dynamic_cont': [
            'Idx_eGFR (mL/min/1.73m²)_Last30d_mean',
            'Lab_Creatinine (µmol/l)_Last30d_mean',
            'Lab_Glucose (mmol/l)_Last30d_mean',
            'Lab_Glycated hemoglobin (HbA1c) (%)_Last30d_mean',
            'Lab_HDL cholesterol (mmol/l)_Last30d_mean',
            'Lab_LDL cholesterol (mmol/l)_Last30d_mean',
            'Lab_Total cholesterol (mmol/l)_Last30d_mean',
            'OrganLab_Proteinuria (mg/mmol)_Last30d_mean',
            'Vir_BKV (copies/ml)_Last30d_max',
            'Vital_Patient BMI (kg/m²)_Last30d_mean',
            'Vital_Patient diastolic BP (mmHg)_Last30d_mean',
            'Vital_Patient height (cm)_Last30d_mean',
            'Vital_Patient systolic BP (mmHg)_Last30d_mean',
            'Vital_Patient weight (kg)_Last30d_mean',
            'Hosp_days_Last30d',
            'Vital_Patient age (years)_Current',
            'Vital_Transplant age (days)_Current',
            'Lab_Creatinine (µmol/l)_Last30d_mean_dt',
            'Lab_Glucose (mmol/l)_Last30d_mean_dt',
            'Lab_Glycated hemoglobin (HbA1c) (%)_Last30d_mean_dt',
            'Lab_Total cholesterol (mmol/l)_Last30d_mean_dt',
            'OrganLab_Proteinuria (mg/mmol)_Last30d_mean_dt',
            'Vir_BKV (copies/ml)_Last30d_max_dt',
            'Vital_Patient BMI (kg/m²)_Last30d_mean_dt',
            'InfGrp_enterobacterales_Last30d_dt',
            'InfGrp_gn_nonfermenters_Last30d_dt',
            'InfGrp_gram_positive_Last30d_dt',
            'InfGrp_clostridium_Last30d_dt',
        ],
    },
}