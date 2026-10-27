# aiidkit-seq-late-fusion

Recurrent models that predict bacterial infection in the next 30 days after kidney transplantation, updated every month.
Baseline and longitudinal predictors are processed in separate pathways and combined at the output (Late-Linear, Late-Gated).
Part of the AIIDKIT project.

## Data

The data come from the [Swiss Transplant Cohort Study](https://www.stcs.ch) and cannot be shared; access can be requested from the STCS.
No data, predictions or trained models are included.
Each pipeline expects patient-month splits (`train`, `validation`, `test`) prepared from the STCS database.
Input and output paths are set in `config/preprocess_config.py`, `config/preprocess_config_v38.py` and the `fusion_config.py` of each pipeline.

## Structure

```
config/              feature sets and preprocessing settings
fusion/              main analysis
fusion_pathogens/    pathogen-specific models
```

## Installation

```bash
pip install -r requirements.txt    # Python 3.14
```

## Usage

Run the scripts from the pipeline folder in the order below. All random seeds are fixed.

**Main analysis**

```bash
export PYTHONPATH=$PWD:$PWD/fusion && cd fusion
```

| Step | Scripts | Output |
| --- | --- | --- |
| Preprocessing | `preprocess/02_run_preprocess.py` (`01`, `03`, `04`: diagnostics) | preprocessed splits |
| Training | `exp_generative.py`, `exp_seq.py`, `exp_trees.py` | log error-ratio, recurrent and tree-based models |
| Performance | `statistical_test.py`, `calibration_statistical_test.py`, `evaluate.py` | Table 2, discrimination, calibration, per-seed results |
| Periods | `stratified_bootstrap_clinical_period.py` | Figure 3 |
| Subgroups | `create_metadata/create_patient_metadata.py`, `stratified_bootstrap_stats.py`, `stratified_bootstrap_plot.py` | Figure 4 |
| Attribution | `attribution_compute.py`, `attribution_plot_4_panel.py` | Figure 5 |
| Clustering | `predict_train.py`, then `clustering/step1` to `step3` and `profile_step1` to `profile_step3` | Figure 6 |
| Log error-ratio | `attribution_compute.py` with `USE_LLR = True`, `exp_formula_ablation.py`, `outputs_final/paper_explorations/figures/log_error_ratio.py` (run from its folder) | Figure 7 |
| Cohort and model selection | `outputs_final/paper_explorations/`: `cohort_summary.py`, `sample_size.py`, `val_backbone_selection.py`, `val_hidden_size_selection.py`; `tree_hparam_search.py` | Table 1, sample size, cell and hidden size |

**Pathogen-specific models**

```bash
export PYTHONPATH=$PWD:$PWD/fusion_pathogens && cd fusion_pathogens
```

| Step | Scripts | Output |
| --- | --- | --- |
| Preprocessing | `preprocess/add_group_labels.py`, `preprocess/run_preprocess.py` | pathogen-group labels, preprocessed splits |
| Training | `exp_seq.py` | one model per pathogen group |
| Evaluation | `evaluate_pathogens.py`, `report_pathogens.py` | Figure 8 |