# aiidkit-seq-late-fusion

Recurrent models that predict bacterial infection in the next 30 days after kidney transplantation, updated every month.
Baseline and longitudinal predictors are processed in separate pathways and combined at the output (Late-Linear, Late-Gated).
Part of the AIIDKIT project.

## Data

The data come from the [Swiss Transplant Cohort Study](https://www.stcs.ch) and from HCFMB (Botucatu, Brazil), and cannot be shared; access to the STCS data can be requested from the STCS.
No data, predictions or trained models are included.
Each pipeline expects patient-month splits (`train`, `validation`, `test`) prepared from the STCS database.
Input and output paths are set in `config/preprocess_config.py`, `config/preprocess_config_v38.py`, the `fusion_config.py` of each pipeline and `fusion/external_validation/ev_config.py`.

## Structure

```
config/                         feature sets and preprocessing settings
fusion/                         main analysis
fusion/external_validation/     external validation in HCFMB
fusion_pathogens/               pathogen-specific models
```

## Installation

```bash
pip install -r requirements.txt    # Python 3.14
```

## Usage

Run the scripts from the pipeline folder in the order below. All random seeds are fixed.
Figures and tables refer to the main text; "appendix" refers to the supplementary appendix.

**Main analysis**

```bash
export PYTHONPATH=$PWD:$PWD/fusion && cd fusion
```

| Step | Scripts | Output |
| --- | --- | --- |
| Preprocessing | `preprocess/02_run_preprocess.py` (`01`, `03`, `04`: diagnostics) | preprocessed splits |
| Training | `exp_generative.py`, `exp_seq.py`, `exp_trees.py` | log error-ratio, recurrent and tree-based models |
| Performance | `statistical_test.py`, `calibration_statistical_test.py`, `evaluate.py` | Table 2, appendix tables 6, 14, 15 |
| Periods | `stratified_bootstrap_clinical_period.py` | Figure 2, appendix table 16 |
| Subgroups | `create_metadata/create_patient_metadata.py`, `stratified_bootstrap_stats.py`, `stratified_bootstrap_plot.py` | Figure 5, appendix figures 2 and 4 |
| Attribution | `attribution_compute.py`, `attribution_plot.py` | Figure 6 |
| Clustering | `predict_train.py`, then `clustering/step1` to `step3` and `profile_step1` to `profile_step3` | Figure 7, appendix tables 12, 21, 22 |
| Log error-ratio | `attribution_compute.py` with `USE_LLR = True`, `outputs_final/paper_explorations/figures/log_error_ratio.py` (run from its folder), `exp_formula_ablation.py` | appendix figure 1, appendix table 9 |
| Cohort and model selection | `outputs_final/paper_explorations/`: `cohort_summary.py`, `sample_size.py`, `val_backbone_selection.py`, `val_hidden_size_selection.py`; `tree_hparam_search.py` | Table 1, appendix tables 3, 7a, 7b, sample size, tree hyperparameters |

**Pathogen-specific models**

```bash
export PYTHONPATH=$PWD:$PWD/fusion_pathogens && cd fusion_pathogens
```

| Step | Scripts | Output |
| --- | --- | --- |
| Preprocessing | `preprocess/add_group_labels.py`, `preprocess/run_preprocess.py` | pathogen-group labels, preprocessed splits |
| Training | `exp_seq.py` | one model per pathogen group |
| Evaluation | `evaluate_pathogens.py`, `report_pathogens.py` | Figure 3 |

**External validation**

Needs the trained models of both pipelines and the outputs of `fusion/attribution_compute.py`.
HCFMB and STCS data are read from `local/` in this folder (see `ev_config.py`).

```bash
export PYTHONPATH=$PWD:$PWD/fusion && cd fusion/external_validation
```

| Step | Scripts | Output |
| --- | --- | --- |
| Data | `01_profile_brazil.py` to `06_build_pathogen_dataset.py` | HCFMB data in the STCS format, locked test set, appendix table 10 |
| Models with all predictors | `07_all_predictors_model.py`, `08_all_predictors_group_models.py` | models applied without retraining |
| Models with shared predictors | `09_shared_predictors_model.py` to `13_shared_predictors_group_finetune.py` | trained on STCS, on HCFMB, and fine-tuned; appendix table 11 |
| Learning curves | `14_learning_curve.py`, `15_learning_curve_groups.py` | Figure 4 |
| Attribution | `16_feature_importance.py` | appendix figure 3 |
| Tables | `17_results_tables.py` | appendix tables 17 to 20 |