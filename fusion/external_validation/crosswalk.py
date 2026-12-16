"""Mapping of the 100 STCS model predictors onto the HCFMB data (appendix table 10).

Every predictor of config.features_v37 'selected' has one entry (check_complete() enforces it).

status
  available  same concept and unit, read from one HCFMB column
  derived    same concept, computed from one or more HCFMB columns
  partial    concept partly covered (subset of patients, coarser coding or a proxy)
  absent     not in the HCFMB export; set to missing and filled by the STCS rules

The 'rule' text describes what step 03 implements.
"""

from config.features_v37 import V37_FEATURES

SEL = V37_FEATURES['selected']

A, D, P, X = 'available', 'derived', 'partial', 'absent'


def _e(status, source='', rule='', note=''):
    return dict(status=status, brazil_source=source, rule=rule, note=note)


CROSSWALK = {
    # Baseline, binary
    '24h Urine Collection': _e(X, note='No equivalent in the export.'),
    'ABO compatible': _e(X, note='Donor blood group not exported.'),
    'Delayed graft function': _e(X, note='Not exported.'),
    'Donor Altruistic': _e(X, note='Not exported.'),
    'Donor KPD': _e(X, note='Not exported.'),
    'Immu_cm_b': _e(X, note='B-cell crossmatch not exported.'),
    'Immu_cm_t': _e(X, note='T-cell crossmatch not exported.'),
    'Patient Sex': _e(A, 'patient_sex', 'M->1, F->0'),
    'Previous pregnancy': _e(D, 'pregnancy_count_pre_tx, patient_sex',
                             'female & count>0 ->1; female & count==0 ->0; male ->0 (as in STCS); female & NaN -> NaN'),
    'Previous transfusion': _e(D, 'previous_transfusion_source_value', "'0'->0; any count>0 or '>10' ->1; NaN->NaN"),
    'Mismatch HLA-DQB1_missing': _e(X, note='HLA-DQB1 not exported: the flag is 1 for every HCFMB patient.'),

    # Baseline, nominal
    'Dialysis Type (Pre-Tx)': _e(D, 'dialysis_access_pre_tx',
                                 'FISTULA_ARTERIOVENOSA / CATETER_VENOSO_CENTRAL -> 0 (HD); CATETER_TENCKHOFF -> 1 (PD); NaN -> -1',
                                 'In the STCS, -1 is mostly pre-emptive transplantation.'),
    'Donor Blood group': _e(X),
    'Donor Cause of death': _e(P, 'donor_cause_of_death_class, donor_type',
                               'TCE/OTHER_TRAUMA -> 3 (CTR); HSA/HEMORRHAGIC_STROKE -> 2 (CHE); ISCHEMIC_STROKE/CEREBROVASCULAR_UNSPECIFIED -> 1 (CDI); '
                               'HYPOXIC_ANOXIC_INJURY -> 0 (ANX); OTHER/OTHER_NEUROLOGIC -> 5 (OTH); living donor -> -1'),
    'Donor Sex': _e(X),
    'Donor Type': _e(P, 'donor_type, living_donor',
                     'Falecido -> 0 (DBD); Vivo -> 2 (Living related)',
                     'HCFMB has no DCD donors and does not distinguish related from unrelated living donors; '
                     'donor_type is used.'),
    'Etiology': _e(X, note='Primary kidney disease not exported.'),
    'Nephrectomy': _e(X),
    'Patient Blood group': _e(A, 'patient_blood_group', 'strip Rh sign; O->0, A->1, AB->2, B->3'),
    'Patient Ethnicity': _e(D, 'patient_ethnicity',
                            'BRANCA->2 (Caucasian); NEGRA->0 (African); AMARELA->1 (Asian); PARDA->3 (Other); NAO DEFINIDA->-1',
                            'PARDA (mixed) has no STCS counterpart.'),
    'Procedure provider': _e(X, note='Swiss transplant center; for the published model, predictions are averaged '
                                    'over the six center codes.'),
    'Re-transplant': _e(D, 're_transplant', '0 -> 0 (First); 1 -> 1 (Re)'),
    'Serology CMV': _e(X, note='Not exported.'),
    'Serology EBV': _e(X),
    'Serology HCV': _e(P, 'serology_pre_tx', 'recipient HCV+ known; donor status unknown -> cannot form D/R code; set -1',
                       'Recipient-only.'),
    'Serology HIV': _e(X),
    'Serology HSV': _e(X),
    'Serology Toxoplasmosis': _e(X),
    'Serology VZV': _e(X),

    # Baseline, continuous and ordinal
    'Asystolic ischemia': _e(X, note='Not exported (anastomosis times are a different quantity).'),
    'Cold ischemia time (hours)': _e(D, 'cold_ischemia_time_hours_component, cold_ischemia_time_minutes_component', 'hours + minutes/60',
                                     ''),
    'DGF duration (days)': _e(X),
    'Donor Age at transplant (years)': _e(P, 'deceased_donor_age_years', 'deceased donors only; living donors -> NaN -> train median'),
    'Patient Age at transplant (years)': _e(A, 'patient_age_at_transplant_years'),
    'Transplantation year': _e(X, note='No calendar dates in the export.'),
    'Graft recovery score': _e(X),
    'Mismatch HLA-A': _e(P, 'mismatch_hla_sum_source_scale', 'only the A+B+DR sum (0-6) is exported; per-locus values unknown',
                         'Set only where the sum determines them (0 or 6); otherwise missing.'),
    'Mismatch HLA-B': _e(P, 'mismatch_hla_sum_source_scale', 'see Mismatch HLA-A'),
    'Mismatch HLA-DQB1': _e(X),
    'Mismatch HLA-DRB1': _e(P, 'mismatch_hla_sum_source_scale', 'see Mismatch HLA-A'),
    'Patient Previous transplant count (any organ)': _e(A, 'patient_previous_transplant_count_any_organ'),
    'Previous transplant count (kidney)': _e(P, 'patient_previous_transplant_count_any_organ', 'assume all previous transplants are kidney'),
    'pretx_creatinine': _e(X, note='No pre-transplant laboratory values in the export.'),

    # Longitudinal, continuous
    'Idx_eGFR (mL/min/1.73m²)_Last30d_mean': _e(A, 'idx_egfr_ml_min_1_73m2', 'mean of visits in window',
                                                 'HCFMB values are capped at 150.'),
    'Lab_Creatinine (µmol/l)_Last30d_mean': _e(A, 'lab_creatinine_umol_l', 'mean of visits in window', 'Already converted to µmol/l (88.4 = 1 mg/dl).'),
    'Lab_Glucose (mmol/l)_Last30d_mean': _e(A, 'lab_glucose_mmol_l', 'mean of visits in window',
                                             'Implausible values are set to missing by the STCS plausible ranges.'),
    'Lab_Glycated hemoglobin (HbA1c) (%)_Last30d_mean': _e(X),
    'Lab_HDL cholesterol (mmol/l)_Last30d_mean': _e(X),
    'Lab_LDL cholesterol (mmol/l)_Last30d_mean': _e(X),
    'Lab_Total cholesterol (mmol/l)_Last30d_mean': _e(X),
    'OrganLab_Proteinuria (mg/mmol)_Last30d_mean': _e(X),
    'Vir_BKV (copies/ml)_Last30d_max': _e(X, note='No viral load in the export.'),
    'Vital_Patient BMI (kg/m²)_Last30d_mean': _e(A, 'vital_patient_bmi_kg_m2', 'mean of visits in window'),
    'Vital_Patient diastolic BP (mmHg)_Last30d_mean': _e(D, 'vital_blood_pressure_source_value', "parse 'SYS/DIA' -> DIA; mean in window"),
    'Vital_Patient height (cm)_Last30d_mean': _e(D, 'vital_patient_weight_kg, vital_patient_bmi_kg_m2', '100*sqrt(weight/BMI) at visits with both'),
    'Vital_Patient systolic BP (mmHg)_Last30d_mean': _e(D, 'vital_blood_pressure_source_value', "parse 'SYS/DIA' -> SYS; mean in window"),
    'Vital_Patient weight (kg)_Last30d_mean': _e(A, 'vital_patient_weight_kg', 'mean of visits in window'),
    'Hosp_days_Last30d': _e(X, note='Not exported.'),
    'Vital_Patient age (years)_Current': _e(D, 'patient_age_at_transplant_years, obs_end_days', 'age_at_tx + window_end_days/365.25'),
    'Vital_Transplant age (days)_Current': _e(D, 'obs_end_days', 'window end day (30*n), as in STCS'),
    'Lab_Creatinine (µmol/l)_Last30d_mean_dt': _e(D, 'lab_creatinine_umol_l', 'computed by the STCS rule from window observations'),
    'Lab_Glucose (mmol/l)_Last30d_mean_dt': _e(D, 'lab_glucose_mmol_l', 'STCS rule'),
    'Lab_Glycated hemoglobin (HbA1c) (%)_Last30d_mean_dt': _e(X, note='Never observed: log1p(t+1) by the STCS rule.'),
    'Lab_Total cholesterol (mmol/l)_Last30d_mean_dt': _e(X, note='Never observed: log1p(t+1).'),
    'OrganLab_Proteinuria (mg/mmol)_Last30d_mean_dt': _e(X, note='Never observed: log1p(t+1).'),
    'Vir_BKV (copies/ml)_Last30d_max_dt': _e(X, note='Never observed: log1p(t+1).'),
    'Vital_Patient BMI (kg/m²)_Last30d_mean_dt': _e(D, 'vital_patient_bmi_kg_m2', 'STCS rule'),

    # Longitudinal, binary
    'Comorb_Cardiovascular_Last30d': _e(X),
    'Comorb_Malignancy_Last30d': _e(X),
    'Hosp_inpatient_Last30d': _e(X),
    'Immu_AntiHLA_Last30d': _e(X),
    'Inf_Bacteria_Last30d': _e(D, 'inf_suspected_infection, inf_infection_agents',
                               'any bacterial agent recorded at a visit in the window',
                               'As in the STCS, any recorded bacterial infection counts.'),
    'Inf_Fungi_Last30d': _e(D, 'inf_suspected_infection, inf_infection_agents', 'any fungal agent in window'),
    'Inf_Unknown_Last30d': _e(P, 'inf_suspected_infection, inf_infection_agents', "'Undetermined' agent in window"),
    'Inf_Virus_Last30d': _e(D, 'inf_suspected_infection, inf_infection_agents', 'any viral agent in window'),
    'MedCat_immunosuppression_Last30d': _e(D, 'med_immunosuppressant_1, med_immunosuppressant_2, med_immunosuppressant_3', 'any maintenance immunosuppressant'),
    'MedCat_induction_Last30d': _e(D, 'initial_immunosuppression_pre_tx', 'TIMOGLOBULINA or BASILIXIMAB -> 1 at time steps 0 and 1 (STCS pattern)'),
    'MedCat_infection prophylaxis_Last30d': _e(X, note='Not exported.'),
    'MedCat_other_Last30d': _e(X),
    'Med_Antibiotic prophylaxis_Last30d': _e(X),
    'Med_Antibiotic treatment_Last30d': _e(X),
    'Med_Antihypertensive_Last30d': _e(X),
    'Med_Antimetabolite_Last30d': _e(D, 'med_immunosuppressant_1, med_immunosuppressant_2, med_immunosuppressant_3', 'micofenolato sodico/mofetil, azatioprina'),
    'Med_Antithrombotic_Last30d': _e(X),
    'Med_Antiviral prophylaxis_Last30d': _e(X),
    'Med_CNI_Last30d': _e(D, 'med_immunosuppressant_1, med_immunosuppressant_2, med_immunosuppressant_3', 'tacrolimo, ciclosporina'),
    'Med_Diabetes treatment_Last30d': _e(X),
    'Med_Diuretic_Last30d': _e(X),
    'Med_Induction_Last30d': _e(D, 'initial_immunosuppression_pre_tx', 'same as MedCat_induction'),
    'Med_Lipid lowering_Last30d': _e(X),
    'Med_Other drugs_Last30d': _e(X),
    'Med_Rejection treatment_Last30d': _e(X),
    'Med_Steroids_Last30d': _e(D, 'med_immunosuppressant_1, med_immunosuppressant_2, med_immunosuppressant_3, initial_immunosuppression_pre_tx', 'prednisona at a visit; PREDNISONA/METILPREDNISOLONA at tx for steps 0-1'),
    'Med_mTOR inhibitor_Last30d': _e(D, 'med_immunosuppressant_1, med_immunosuppressant_2, med_immunosuppressant_3', 'sirolimo, everolimo'),
    'OrgEv_ATN_Last30d': _e(X),
    'OrgEv_BKV nephropathy_Last30d': _e(X),
    'OrgEv_CNI nephrotoxicity_Last30d': _e(X),
    'OrgEv_Lymphocele_Last30d': _e(X),
    'OrgEv_Tpx-related re-surgery_Last30d': _e(X),
    'Rej_Biops proven rj_Last30d': _e(X),
}

# HCFMB columns without an STCS predictor (listed in the step 02 report)
BRAZIL_ONLY = [
    'panel_reactive_antibody_pre_tx', 'diabetes_history_pre_tx', 'hypertension_history_pre_tx',
    'dyslipidemia_history_pre_tx', 'smoking_history_pre_tx', 'myocardial_infarction_history_pre_tx',
    'stroke_history_pre_tx', 'anti_hbs_status_pre_tx', 'dialysis_start_date_pre_tx',
    'lab_hemoglobin_source_units', 'lab_potassium_source_units', 'idx_egfr_slope_source_units',
    'donor_creatinine_source_units', 'donor_diabetes', 'donor_hypertension', 'donor_vascular_disease',
    'double_j_stent_at_transplant', 'arterial_anastomosis_time_source_units',
    'venous_anastomosis_time_source_units', 'consultation_type', 'in_maintenance_at_3_months',
    'inf_suspected_infection', 'transplant_performed_externally',
]


# Pathogen-specific models (v3.8): the v3.7 predictors and these 8 inputs, built in step 06 from the
# pathogens recorded at HCFMB visits, in the same way as Inf_Bacteria_Last30d.
CROSSWALK_V38_EXTRA = {}
for _g in ['enterobacterales', 'gn_nonfermenters', 'gram_positive', 'clostridium']:
    CROSSWALK_V38_EXTRA[f'InfGrp_{_g}_Last30d'] = _e(
        D, 'inf_infection_agents + pathogens.AGENT_TO_GROUP',
        f'1 if a pathogen of group {_g} is recorded at a visit in the window',
        'STCS counts clinically significant infections only; HCFMB records every pathogen '
        '(relevant for CoNS in gram_positive and Proteus in enterobacterales).')
    CROSSWALK_V38_EXTRA[f'InfGrp_{_g}_Last30d_dt'] = _e(
        D, 'InfGrp_{g}_Last30d', 'STCS v3.8 rule: log1p(windows since the last window with the flag = 1)')


def selected_by_block(version='v3.7'):
    """Model inputs of a feature version, by input block."""
    if version == 'v3.7':
        sel = SEL
    else:
        from config.features_v38 import V38_FEATURES
        sel = V38_FEATURES['selected']
    return {'static_cat': list(sel['static_cat']), 'static_cont': list(sel['static_cont']),
            'dynamic_cont': list(sel['dynamic_cont']), 'dynamic_binary': list(sel['dynamic_binary'])}


def crosswalk(version='v3.7'):
    """Crosswalk of a feature version."""
    return CROSSWALK if version == 'v3.7' else {**CROSSWALK, **CROSSWALK_V38_EXTRA}


def check_complete(version='v3.7'):
    """Check that every model input has exactly one crosswalk entry."""
    cw = crosswalk(version)
    feats = [f for fl in selected_by_block(version).values() for f in fl]
    missing = [f for f in feats if f not in cw]
    extra = [f for f in cw if f not in feats]
    if missing or extra:
        raise KeyError(f'crosswalk out of sync with features {version} selected: missing={missing} extra={extra}')
    return feats