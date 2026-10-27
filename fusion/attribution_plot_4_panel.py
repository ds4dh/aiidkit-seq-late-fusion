"""Four-panel attribution figure (Figure 5), from the files written by attribution_compute.py.

A: integrated-gradients attribution of the 15 longitudinal predictors with the largest mean absolute attribution.
B: mean absolute attribution by month of the six largest longitudinal predictors, excluding time since transplantation.
C: share of the prediction from the longitudinal and baseline pathways by month.
D: permutation importance of the eight most important baseline predictors.

Usage: python attribution_plot_4_panel.py [INPUT_DIR OUTPUT_DIR]
"""

import os
import sys
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Settings
INPUT_DIR              = 'outputs_final/attribution_results_compute_perm_500'
OUTPUT_DIR             = 'outputs_final/paper_explorations/figures'
OUTFILE                = 'fig_attribution_4panel.png'

BEESWARM_TOP_N         = 15  # panel A
TEMPORAL_N_FEATS       = 6  # panel B
PERM_TOP_N             = 8  # panel D
MIN_PATIENTS_PER_MONTH = 50  # minimum patients per month in panels B and C
MAX_BEESWARM_PTS       = 2000
MAX_MONTH              = 80  # last month shown in panels B and C

BEESWARM_INCLUDE_STATIC = False
EXCLUDE_CLOCK_BEESWARM   = False

# Column names in attribution_per_feature.csv
KIND_COLS       = ['modality', 'feature_kind', 'kind', 'feature_type']
PERM_VALUE_COLS = ['perm_importance', 'perm_mean', 'permutation_importance']
PERM_LO_COLS    = ['perm_ci_lo', 'perm_lo', 'perm_ci_low']
PERM_HI_COLS    = ['perm_ci_hi', 'perm_hi', 'perm_ci_high']
PERM_METRIC_LABEL = 'Permutation importance (\u0394 AUROC)'
PERM_NULL          = 0.0

SHOW_AGREEMENT     = False

# Layout
MM            = 1.0 / 25.4
FIG_W_MM      = 190
FIG_H_MM      = 195
HEIGHT_RATIOS = [1.7, 1.0, 1.0]
WIDTH_RATIOS  = [1.52, 1.0]
SHORT_LABELS  = True
STRIP_UNITS   = True

if len(sys.argv) >= 3:
    INPUT_DIR, OUTPUT_DIR = sys.argv[1], sys.argv[2]

# Colours (Okabe-Ito): longitudinal orange, baseline blue
COL_DYNAMIC = '#E69F00'
COL_STATIC  = '#0072B2'
COL_NS      = '#9AA0A6'
COL_SIG     = '#4D4D4D'
SHAP_CMAP   = LinearSegmentedColormap.from_list('shapby', ['#1E88E5', '#D81B60'])
PALETTE6    = ['#E69F00', '#56B4E9', '#009E73', '#D55E00', '#CC79A7', '#0072B2']

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.titlesize': 9, 'axes.linewidth': 0.8,
    'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
    'figure.dpi': 140,
})

CLOCK_SUBSTRINGS            = ('Transplant age',)
EXCLUDE_DT = True  # exclude time-since-last-measurement predictors from panel B
_DT = ('_dt',) if EXCLUDE_DT else ()

EXCLUDE_SUBSTRINGS          = (CLOCK_SUBSTRINGS if EXCLUDE_CLOCK_BEESWARM else ())
TEMPORAL_EXCLUDE_SUBSTRINGS = CLOCK_SUBSTRINGS + _DT

_PREFIXES = ['MedCat_', 'OrganLab_', 'Comorb_', 'OrgEv_', 'Lab_', 'Vital_', 'Idx_',
             'Med_', 'Inf_', 'Vir_', 'Rej_', 'Immu_']
_SUFFIXES = ['_Last30d_mean', '_Last30d_max', '_Last30d', '_Current', '_monitored']

# Display names of the predictors
DISPLAY_NAMES = {
    '24h Urine Collection': '24h urine collection',
    'ABO compatible': 'ABO compatible',
    'Delayed graft function': 'Delayed graft function',
    'Dialysis Type (Pre-Tx)': 'Dialysis type (pre-Tx)',
    'Donor Blood group': 'Donor blood group',
    'Donor Cause of death': 'Donor cause of death',
    'Donor Sex': 'Donor sex',
    'Donor Type': 'Donor type',
    'Etiology': 'Etiology',
    'Graft recovery score': 'Graft recovery score',
    'Immu_cm_b': 'B-cell crossmatch',
    'Immu_cm_t': 'T-cell crossmatch',
    'Mismatch HLA-A': 'HLA-A mismatch',
    'Mismatch HLA-B': 'HLA-B mismatch',
    'Mismatch HLA-DQB1': 'HLA-DQB1 mismatch',
    'Mismatch HLA-DRB1': 'HLA-DRB1 mismatch',
    'Nephrectomy': 'Nephrectomy',
    'Patient Blood group': 'Patient blood group',
    'Patient Ethnicity': 'Patient ethnicity',
    'Patient Previous transplant count (any organ)': 'Prior transplants (any organ)',
    'Patient Sex': 'Patient sex',
    'Previous pregnancy': 'Previous pregnancy',
    'Previous transfusion': 'Previous transfusion',
    'Previous transplant count (kidney)': 'Prior kidney transplants',
    'Procedure provider': 'Procedure provider',
    'Re-transplant': 'Re-transplant',
    'Serology CMV': 'CMV serology',
    'Serology EBV': 'EBV serology',
    'Serology HCV': 'HCV serology',
    'Serology HIV': 'HIV serology',
    'Serology HSV': 'HSV serology',
    'Serology Toxoplasmosis': 'Toxoplasma serology',
    'Serology VZV': 'VZV serology',
    'Asystolic ischemia': 'Asystolic ischemia',
    'Cold ischemia time (hours)': 'Cold ischemia time',
    'DGF duration (days)': 'DGF duration',
    'Donor Age at transplant (years)': 'Donor age at Tx',
    'Patient Age at transplant (years)': 'Age at transplant',
    'Transplantation year': 'Transplant year',
    'MedCat_immunosuppression_Last30d': 'Immunosuppression',
    'MedCat_induction_Last30d': 'Induction',
    'MedCat_infection prophylaxis_Last30d': 'Infection prophylaxis',
    'MedCat_other_Last30d': 'Other medication',
    'Comorb_Cardiovascular_Last30d': 'Cardiovascular comorbidity',
    'Comorb_Malignancy_Last30d': 'Malignancy comorbidity',
    'Immu_AntiHLA_Last30d': 'Anti-HLA antibodies',
    'Inf_Bacteria_Last30d': 'Recent bacterial infection',
    'Inf_Fungi_Last30d': 'Recent fungal infection',
    'Inf_Unknown_Last30d': 'Recent unknown infection',
    'Inf_Virus_Last30d': 'Recent viral infection',
    'Med_Antibiotic prophylaxis_Last30d': 'Antibiotic prophylaxis',
    'Med_Antibiotic treatment_Last30d': 'Antibiotic treatment',
    'Med_Antihypertensive_Last30d': 'Antihypertensive',
    'Med_Antimetabolite_Last30d': 'Antimetabolite',
    'Med_Antithrombotic_Last30d': 'Antithrombotic',
    'Med_Antiviral prophylaxis_Last30d': 'Antiviral prophylaxis',
    'Med_CNI_Last30d': 'CNI',
    'Med_Diabetes treatment_Last30d': 'Diabetes treatment',
    'Med_Diuretic_Last30d': 'Diuretic',
    'Med_Induction_Last30d': 'Induction therapy',
    'Med_Lipid lowering_Last30d': 'Lipid-lowering',
    'Med_Other drugs_Last30d': 'Other drugs',
    'Med_Rejection treatment_Last30d': 'Rejection treatment',
    'Med_Steroids_Last30d': 'Steroids',
    'Med_mTOR inhibitor_Last30d': 'mTOR inhibitor',
    'OrgEv_ATN_Last30d': 'ATN',
    'OrgEv_BKV nephropathy_Last30d': 'BKV nephropathy',
    'OrgEv_CNI nephrotoxicity_Last30d': 'CNI nephrotoxicity',
    'OrgEv_Lymphocele_Last30d': 'Lymphocele',
    'OrgEv_Obstruction_Last30d': 'Obstruction',
    'OrgEv_Tpx-related re-surgery_Last30d': 'Tx-related re-surgery',
    'Rej_Biops proven rj_Last30d': 'Biopsy-proven rejection',
    'Rej_Clinically suspected rj_Last30d': 'Clinically suspected rejection',
    'Vir_BKV (copies/ml)_monitored': 'BKV monitored',
    'Lab_Glycated hemoglobin (HbA1c) (%)_monitored': 'HbA1c monitored',
    'Lab_Glucose (mmol/l)_monitored': 'Glucose monitored',
    'Hospital stay duration (days)': 'Hospital stay duration',
    'Idx_eGFR (mL/min/1.73m\u00b2)_Last30d_mean': 'eGFR',
    'Lab_Creatinine (\u00b5mol/l)_Last30d_mean': 'Creatinine',
    'Lab_Glucose (mmol/l)_Last30d_mean': 'Glucose',
    'Lab_Glycated hemoglobin (HbA1c) (%)_Last30d_mean': 'HbA1c',
    'Lab_HDL cholesterol (mmol/l)_Last30d_mean': 'HDL cholesterol',
    'Lab_LDL cholesterol (mmol/l)_Last30d_mean': 'LDL cholesterol',
    'Lab_Total cholesterol (mmol/l)_Last30d_mean': 'Total cholesterol',
    'OrganLab_Proteinuria (mg/mmol)_Last30d_mean': 'Proteinuria',
    'Vir_BKV (copies/ml)_Last30d_max': 'BKV load',
    'Vital_Patient BMI (kg/m\u00b2)_Last30d_mean': 'BMI',
    'Vital_Patient age (years)_Current': 'Patient age',
    'Vital_Patient diastolic BP (mmHg)_Last30d_mean': 'Diastolic BP',
    'Vital_Patient height (cm)_Last30d_mean': 'Height',
    'Vital_Patient systolic BP (mmHg)_Last30d_mean': 'Systolic BP',
    'Vital_Patient weight (kg)_Last30d_mean': 'Weight',
    'Vital_Transplant age (days)_Current': 'Transplant age',
    'Lab_Creatinine (µmol/l)_Last30d_mean_dt': 'Creatinine (Δt)',
    'Lab_Glucose (mmol/l)_Last30d_mean_dt': 'Glucose (Δt)',
    'Lab_Total cholesterol (mmol/l)_Last30d_mean_dt': 'Total cholesterol (Δt)',
    'Lab_Glycated hemoglobin (HbA1c) (%)_Last30d_mean_dt': 'HbA1c (Δt)',
    'OrganLab_Proteinuria (mg/mmol)_Last30d_mean_dt': 'Proteinuria (Δt)',
    'Vir_BKV (copies/ml)_Last30d_max_dt': 'BKV (Δt)',
    'Vital_Patient BMI (kg/m²)_Last30d_mean_dt': 'BMI (Δt)',
}


def _is_excluded(name):
    """Return True if the predictor is excluded from panel A."""
    return any(s in str(name) for s in EXCLUDE_SUBSTRINGS)


def clean_label(name):
    """Return the display name of a predictor."""
    s = str(name)
    if s in DISPLAY_NAMES:
        return DISPLAY_NAMES[s]
    if SHORT_LABELS:
        for p in _PREFIXES:
            if s.startswith(p):
                s = s[len(p):]; break
        for q in _SUFFIXES:
            if s.endswith(q):
                s = s[:-len(q)]; break
    if STRIP_UNITS:
        s = re.sub(r'\s*\([^)]*\)', '', s)
    return s.replace('_', ' ').strip()


def cap_count(df):
    """Return the count used for the minimum-patients rule."""
    return df['n_patients'] if 'n_patients' in df.columns else df['n_windows']


def _pick_col(df, candidates, required=True, what=''):
    """Return the first candidate column present in df."""
    for c in candidates:
        if c in df.columns:
            return c
    if required:
        raise KeyError(f'none of {candidates} found for {what}; '
                       f'available columns: {list(df.columns)}')
    return None


# Beeswarm
def _swarm_offsets(x, half_height=0.42, nbins=80, seed=0):
    """Return vertical offsets for the beeswarm points."""
    x = np.asarray(x, float); n = len(x)
    y = np.zeros(n)
    if n == 0 or x.max() <= x.min():
        return y
    edges = np.linspace(x.min(), x.max(), nbins + 1)
    b = np.clip(np.digitize(x, edges) - 1, 0, nbins - 1)
    maxc = max(np.bincount(b).max(), 1)
    rng = np.random.default_rng(seed)
    for bi in np.unique(b):
        idx = np.where(b == bi)[0]; k = len(idx)
        if k == 1:
            continue
        off = np.linspace(-1, 1, k) * (k / maxc)
        rng.shuffle(off)
        y[idx] = off
    return y * half_height


def _color_norm(v):
    """Scale predictor values to [0, 1] for colouring."""
    v = np.asarray(v, float)
    finite = v[np.isfinite(v)]
    if finite.size == 0:
        return np.full_like(v, 0.5)
    if np.unique(finite).size <= 10:
        lo, hi = finite.min(), finite.max()
    else:
        lo, hi = np.nanpercentile(v, [5, 95])
    if hi <= lo:
        return np.full_like(v, 0.5)
    return np.clip((v - lo) / (hi - lo), 0, 1)


def _is_binary_col(col):
    """Return True if the column has at most two values."""
    u = np.unique(np.asarray(col, float)[np.isfinite(col)])
    return u.size <= 2


def _load_direction_meta(pf):
    """Return whether the attribution sign of each predictor is interpretable."""
    meta = {}
    for _, r in pf.iterrows():
        meta[str(r['feature'])] = bool(r.get('direction_interpretable', False))
    return meta


def static_feature_names(npz):
    """Return the names of the static predictors."""
    F = npz['feature']; mod = npz['modality']
    return {str(F[j]) for j in range(len(F)) if str(mod[j]) == 'static'}


def _beeswarm_order(npz, dir_meta, top_n):
    """Return the predictors of panel A ordered by mean absolute attribution."""
    F = npz['feature']; mod = npz['modality']
    sig = npz['signed_ig']; val = npz['feat_value']
    elig, n_dyn, n_stat = [], 0, 0
    for j in range(len(F)):
        name = str(F[j])
        if _is_excluded(name):
            continue
        m = str(mod[j])
        if m == 'dynamic':
            elig.append(j); n_dyn += 1
        elif m == 'static' and BEESWARM_INCLUDE_STATIC:
            if not dir_meta.get(name, False):
                continue
            if not _is_binary_col(val[:, j]):
                continue
            elig.append(j); n_stat += 1
    if not elig:
        raise RuntimeError('No eligible features in npz for the beeswarm.')
    print(f'  beeswarm pool: {n_dyn} dynamic'
          + (f' + {n_stat} binary-static' if BEESWARM_INCLUDE_STATIC else ' (static excluded)'))
    elig = np.array(elig, dtype=int)
    mabs = np.abs(sig[:, elig]).mean(0)
    order = elig[np.argsort(mabs)[::-1][:top_n]]
    is_static = (np.array([str(mod[j]) for j in range(len(F))]) == 'static')
    return order, is_static


# Panels
def panel_beeswarm(ax, fig, npz, dir_meta, top_n=BEESWARM_TOP_N, max_pts=MAX_BEESWARM_PTS):
    """Draw panel A."""
    sig = npz['signed_ig']; val = npz['feat_value']; F = npz['feature']
    order, is_static = _beeswarm_order(npz, dir_meta, top_n)
    rng = np.random.default_rng(0)

    yt, yl = [], []
    for row, j in enumerate(order[::-1]):
        x = sig[:, j]; v = val[:, j]
        if len(x) > max_pts:
            s = rng.choice(len(x), max_pts, replace=False); x, v = x[s], v[s]
        ax.scatter(x, row + _swarm_offsets(x, seed=row), c=_color_norm(v), cmap=SHAP_CMAP,
                   s=5, alpha=0.6, linewidths=0, vmin=0, vmax=1, rasterized=True)
        yt.append(row); yl.append(clean_label(F[j]))

    ax.axvline(0, color='#999', lw=0.7, zorder=0)
    ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=7.5)
    ax.set_ylim(-0.6, top_n - 0.4)
    ax.tick_params(axis='x', labelsize=7)

    ax.set_xlabel('Integrated Gradients attribution (logit)', fontsize=9, labelpad=11)
    ax.text(0.015, -0.150, '\u2190 lower predicted risk', transform=ax.transAxes,
            ha='left', va='top', fontsize=6.6, color='#555')
    ax.text(0.985, -0.150, 'higher predicted risk \u2192', transform=ax.transAxes,
            ha='right', va='top', fontsize=6.6, color='#555')

    ax.set_title('A    Longitudinal predictor attribution (per patient-month)',
                 loc='left', fontsize=9, fontweight='bold', pad=9)

    sm = plt.cm.ScalarMappable(cmap=SHAP_CMAP, norm=plt.Normalize(0, 1)); sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, pad=0.010, fraction=0.022, aspect=26)
    cb.set_ticks([0, 1]); cb.set_ticklabels(['low', 'high'])
    cb.set_label('predictor value', fontsize=7.5); cb.ax.tick_params(labelsize=7)
    cb.outline.set_linewidth(0.6)


def panel_temporal(ax, md, n_feats=TEMPORAL_N_FEATS, cap=MIN_PATIENTS_PER_MONTH, show_xlabel=True):
    """Draw panel B."""
    md = md[cap_count(md) >= cap]
    has_ci = md[md['ci_lo'].notna()]
    has_ci = has_ci[~has_ci['feature'].apply(
        lambda n: any(s in str(n) for s in TEMPORAL_EXCLUDE_SUBSTRINGS))]
    if has_ci.empty:
        ax.set_visible(False); print('  [skip] temporal: no CI-baked features'); return
    feats = (has_ci.groupby('feature')['mean_abs_ig'].mean()
             .sort_values(ascending=False).head(n_feats).index.tolist())
    for i, f in enumerate(feats):
        d = md[md['feature'] == f].sort_values('month'); c = PALETTE6[i % len(PALETTE6)]
        ax.plot(d['month'], d['mean_abs_ig'], color=c, lw=1.5, label=clean_label(f))
        if d['ci_lo'].notna().any():
            ax.fill_between(d['month'], d['ci_lo'], d['ci_hi'], color=c, alpha=0.15, linewidth=0)
    if show_xlabel:
        ax.set_xlabel('Month since transplant', fontsize=9)
    ax.set_ylabel('Mean |IG|', fontsize=7.8)
    ax.tick_params(labelsize=7)
    ax.set_title('B    Temporal attribution',
                 loc='left', fontsize=9, fontweight='bold', pad=6)
    ax.legend(fontsize=6, loc='upper right', bbox_to_anchor=(1.00, 1.15), frameon=False, handlelength=1.2, labelspacing=0.28)


def panel_static_perm(ax, pf, static_names, top_n=PERM_TOP_N):
    """Draw panel D: permutation importance with 95% CIs, ranked by point estimate."""
    try:
        val_c = _pick_col(pf, PERM_VALUE_COLS, what='permutation importance')
    except KeyError as e:
        ax.set_visible(False); print(f'  [skip] static perm panel: {e}'); return
    lo_c   = _pick_col(pf, PERM_LO_COLS, required=False)
    hi_c   = _pick_col(pf, PERM_HI_COLS, required=False)
    kind_c = _pick_col(pf, KIND_COLS, required=False)

    df = pf.copy()
    if kind_c is not None:
        is_stat = df[kind_c].astype(str).str.lower().str.startswith('stat')
    else:
        is_stat = df['feature'].astype(str).isin(static_names)
    st = df[is_stat].dropna(subset=[val_c]).sort_values(val_c, ascending=False).head(top_n)
    if st.empty:
        ax.set_visible(False); print('  [skip] static perm panel: no static rows'); return
    st = st.iloc[::-1]

    y = np.arange(len(st))
    x = st[val_c].values
    has_ci = lo_c is not None and hi_c is not None
    if has_ci:
        lo, hi = st[lo_c].values, st[hi_c].values
    else:
        lo = hi = None

    c   = COL_SIG
    cap = 0.10
    for i in range(len(st)):
        ax.axhline(y[i], color='#000', lw=0.4, alpha=0.05, zorder=0)
        if has_ci:
            ax.plot([lo[i], hi[i]], [y[i], y[i]], color=c, lw=1.3,
                    solid_capstyle='round', zorder=2)
            ax.plot([lo[i], lo[i]], [y[i] - cap, y[i] + cap], color=c, lw=1.0, zorder=2)
            ax.plot([hi[i], hi[i]], [y[i] - cap, y[i] + cap], color=c, lw=1.0, zorder=2)
        ax.scatter(x[i], y[i], s=28, facecolor=c, edgecolor=c, linewidths=1.0, zorder=3)

    ax.axvline(PERM_NULL, color='#666', lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.set_yticks(y); ax.set_yticklabels([clean_label(f) for f in st['feature']], fontsize=6.5)
    ax.set_ylim(-0.7, len(st) - 0.3)
    xlo = float(min(np.nanmin(lo) if has_ci else x.min(), x.min(), PERM_NULL))
    xhi = float(max(np.nanmax(hi) if has_ci else x.max(), x.max()))
    pad = 0.10 * (xhi - xlo + 1e-9)
    ax.set_xlim(xlo - pad, xhi + pad)
    ax.set_xlabel(PERM_METRIC_LABEL, fontsize=9)
    ax.tick_params(labelsize=7)

    ax.set_title('D    Baseline predictors',
                 loc='left', fontsize=9, fontweight='bold', pad=9)


def panel_gate(ax, ec, cap=MIN_PATIENTS_PER_MONTH):
    """Draw panel C."""
    d = ec[cap_count(ec) >= cap].sort_values('month')
    m, frac = d['month'].values, d['dyn_frac_mean'].values
    ax.fill_between(m, 0, frac, color=COL_DYNAMIC, alpha=0.55, label='Longitudinal', linewidth=0)
    ax.fill_between(m, frac, 1, color=COL_STATIC, alpha=0.55, label='Baseline', linewidth=0)
    ax.plot(m, frac, color='#000', lw=1.5)
    if {'dyn_frac_lo', 'dyn_frac_hi'}.issubset(d.columns):
        ax.fill_between(m, d['dyn_frac_lo'], d['dyn_frac_hi'], color='#000', alpha=0.16, linewidth=0)
    ax.axhline(0.5, color='#bbb', ls='--', lw=0.8)
    ax.set_ylim(0, 1); ax.set_xlim(0, min(MAX_MONTH, float(m.max())))
    ax.set_xlabel('Month since transplant', fontsize=9)
    ax.set_ylabel('Share of prediction', fontsize=7.8)
    ax.tick_params(labelsize=7)
    ax.set_title('C    Contribution of the two pathways',
                 loc='left', fontsize=9, fontweight='bold', pad=6)
    ax.legend(loc='lower right', fontsize=7, frameon=False, ncol=2,
              handlelength=1.2, columnspacing=1.0)
    if SHOW_AGREEMENT and 'expert_agree_rate' in d.columns:
        ax2 = ax.twinx()
        ax2.plot(m, d['expert_agree_rate'], color='#333', ls=':', lw=1.3)
        ax2.set_ylim(0, 1); ax2.set_ylabel('Expert agreement', color='#333')
        ax2.spines['top'].set_visible(False)


# Main
def main():
    """Draw and save the figure."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f'reading from {INPUT_DIR}\nwriting to  {OUTPUT_DIR}  (cap = {MIN_PATIENTS_PER_MONTH} patients/month)')

    npz = np.load(os.path.join(INPUT_DIR, 'attribution_window_level.npz'), allow_pickle=True)
    pf  = pd.read_csv(os.path.join(INPUT_DIR, 'attribution_per_feature.csv'))
    md  = pd.read_csv(os.path.join(INPUT_DIR, 'attribution_dynamic_by_month.csv'))
    ec  = pd.read_csv(os.path.join(INPUT_DIR, 'expert_contribution_by_month.csv'))
    dir_meta = _load_direction_meta(pf)
    stat_names = static_feature_names(npz)

    fig = plt.figure(figsize=(FIG_W_MM * MM, FIG_H_MM * MM))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.7, 2.15], hspace=0.34,
                             left=0.155, right=0.90, top=0.94, bottom=0.07)
    axA = fig.add_subplot(outer[0])
    inner = outer[1].subgridspec(2, 2, height_ratios=[1, 1], width_ratios=WIDTH_RATIOS,
                                 hspace=0.62, wspace=0.58)
    axB = fig.add_subplot(inner[0, 0])
    axC = fig.add_subplot(inner[1, 0], sharex=axB)
    axD = fig.add_subplot(inner[:, 1])

    panel_beeswarm(axA, fig, npz, dir_meta)
    panel_temporal(axB, md, show_xlabel=True)
    panel_gate(axC, ec)
    panel_static_perm(axD, pf, stat_names)

    out = os.path.join(OUTPUT_DIR, OUTFILE)
    fig.savefig(out, dpi=300, bbox_inches='tight')
    out_svg = os.path.splitext(out)[0] + '.svg'
    fig.savefig(out_svg, bbox_inches='tight')
    plt.close(fig)
    print('  saved', out)
    print('  saved', out_svg)


if __name__ == '__main__':
    main()