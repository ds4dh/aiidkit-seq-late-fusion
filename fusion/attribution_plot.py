"""Figure 6 (attribution of Late-Gated), drawn from the outputs of attribution_compute.py.

A: integrated gradients (IG) per test patient-month for the top LONG_TOP_N longitudinal and BASE_TOP_N
   baseline predictors, with their permutation importance (decrease in AUROC, 95% CI) on the right.
   Every patient-month is drawn; IG values beyond XLIM are not drawn and are listed in the log.
B: mean |IG| by month for the first TEMPORAL_N predictors of A.
C: share of the output logit from each pathway, by month.

The selections and cropped values are written to figure_selection_log.txt.

Usage: python attribution_plot.py [RUN_DIR [OUTPUT_DIR]]
"""

import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Settings
RUN_DIR = 'outputs_final/attribution/nollr'
OUTPUT_DIR = 'outputs_final/paper_explorations/figures'
OUTFILE = 'fig_attribution.png'

LONG_TOP_N = 10
BASE_TOP_N = 5
TEMPORAL_N = 5
EXCLUDE_PANEL_A = []
EXCLUDE_SUFFIXES = ['_missing']                             # missing-data indicators
EXCLUDE_TEMPORAL = ['Vital_Transplant age (days)_Current']   # equals the x-axis of panel B
EXCLUDE_TEMPORAL_SUFFIXES = ['_dt']                         # time since the last measurement
MIN_PATIENTS_PER_MONTH = 50
MAX_MONTH = 120

XLIM = (-1.25, 2.0)            # IG axis
PERM_XLIM = (-0.004, 0.012)    # permutation axis; larger values go to a second segment (broken axis)
BOTTOM_LR = (0.12, 0.92)       # left and right edges of panels B and C (figure fraction)
BOTTOM_HEIGHT = 0.19           # height of panels B and C (figure fraction)
GAP_A_BC = 0.11                # space between panel A and panels B and C (figure fraction)
LEGEND_LOC_B = 'upper right'
LEGEND_LOC_C = 'lower right'
PANEL_LABELS = ('A', 'B', 'C')

if len(sys.argv) >= 2:
    RUN_DIR = sys.argv[1]
if len(sys.argv) >= 3:
    OUTPUT_DIR = sys.argv[2]

MM = 1.0 / 25.4
FIG_W_MM, FIG_H_MM = 180, 175
COL_DYN, COL_STAT = '#E69F00', '#0072B2'
CMAP = LinearSegmentedColormap.from_list('val', ['#1E88E5', '#D81B60'])
PALETTE = ['#E69F00', '#56B4E9', '#009E73', '#D55E00', '#CC79A7', '#0072B2', '#000000']
FS, FS_SMALL, FS_TITLE = 6.5, 5.5, 7   # font sizes (pt)

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': FS, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.titlesize': FS_TITLE, 'axes.labelsize': FS, 'xtick.labelsize': FS_SMALL + 0.5,
    'ytick.labelsize': FS, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
    'ytick.major.width': 0.6, 'figure.dpi': 140, 'svg.fonttype': 'none',
})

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
    'Patient Age at transplant (years)': 'Patient age at Tx',
    'Transplantation year': 'Transplant year',
    'pretx_creatinine': 'Pre-transplant creatinine',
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
DISPLAY_NAMES['Log-error ratio'] = 'Log-error ratio'

_PREFIXES = ['MedCat_', 'OrganLab_', 'Comorb_', 'OrgEv_', 'Lab_', 'Vital_', 'Idx_',
             'Med_', 'Inf_', 'Vir_', 'Rej_', 'Immu_']
_SUFFIXES = ['_Last30d_mean', '_Last30d_max', '_Last30d', '_Current', '_monitored']


def label(name):
    s = str(name)
    if s in DISPLAY_NAMES:
        return DISPLAY_NAMES[s]
    for p in _PREFIXES:
        if s.startswith(p):
            s = s[len(p):]; break
    for q in _SUFFIXES:
        if s.endswith(q):
            s = s[:-len(q)]; break
    return re.sub(r'\s*\([^)]*\)', '', s).replace('_', ' ').strip()


# Helpers

def swarm_y(x, half=0.40, nbins=120, seed=0):
    x = np.asarray(x, float); y = np.zeros(len(x))
    if len(x) < 2 or x.max() <= x.min():
        return y
    b = np.clip(np.digitize(x, np.linspace(x.min(), x.max(), nbins + 1)) - 1, 0, nbins - 1)
    biggest = np.bincount(b).max()
    rng = np.random.default_rng(seed)
    for k in np.unique(b):
        idx = np.where(b == k)[0]
        if len(idx) > 1:
            off = np.linspace(-1, 1, len(idx)) * len(idx) / biggest
            rng.shuffle(off); y[idx] = off
    return y * half


def colour01(v, binary):
    v = np.asarray(v, float)
    if binary:
        return np.clip(v, 0, 1)
    lo, hi = np.nanpercentile(v, [5, 95])
    return np.full_like(v, 0.5) if hi <= lo else np.clip((v - lo) / (hi - lo), 0, 1)


def beeswarm(ax, A, V, names, binary, rng, log):
    n = len(names)
    for row, j in enumerate(range(n)[::-1]):
        x, v = A[:, j].astype(float), V[:, j].astype(float)
        y = row + swarm_y(x, seed=row)                     # positions from the true values
        c = colour01(v, binary[j])
        if binary[j]:                                      # less frequent value drawn last (on top)
            minority = (v > 0.5) if (v > 0.5).mean() < 0.5 else (v <= 0.5)
            order = np.argsort(minority, kind='stable')
        else:
            order = rng.permutation(len(x))
        inside = order[(x[order] >= XLIM[0]) & (x[order] <= XLIM[1])]
        ax.scatter(x[inside], y[inside], c=c[inside], cmap=CMAP, vmin=0, vmax=1,
                   s=1.2, alpha=0.55, linewidths=0, rasterized=True)
        for side, sel, ext in (('right', x > XLIM[1], x.max()), ('left', x < XLIM[0], x.min())):
            if sel.any():                                   # not drawn; reported for the caption
                log.append(f"  cropped ({side}) {label(names[j])}: {100 * sel.mean():.1f}% of patient-months "
                           f"beyond the axis ({'max' if side == 'right' else 'min'} {ext:.2f})")
    ax.set_yticks(range(n)); ax.set_yticklabels([label(f) for f in names[::-1]])
    ax.set_ylim(-0.6, n - 0.4); ax.set_xlim(*XLIM)
    ax.axvline(0, color='#999', lw=0.6, zorder=0)


def perm_row(perm, f):
    if perm is None or f not in perm.index:
        return None
    r = perm.loc[f]
    if 'change_share' in perm.columns and r.change_share == 0:
        return 'n/a'
    if r.delta_auroc == 0 and r.ci_lo == 0 and r.ci_hi == 0:     # the swap changes nothing
        return 'n/a'
    return float(r.delta_auroc), float(r.ci_lo), float(r.ci_hi)


def forest(axes, names, perm, colour, xlims):
    """Point and 95% CI per row, drawn on one axis or on the segments of a broken axis."""
    for k, (ax, xl) in enumerate(zip(axes, xlims)):
        for row, f in enumerate(names[::-1]):
            r = perm_row(perm, f)
            if r is None or r == 'n/a':
                if k == 0:
                    ax.text(0.5, row, 'not tested' if r is None else 'n/a', transform=ax.get_yaxis_transform(),
                            ha='center', va='center', fontsize=FS_SMALL, color='#999')
                continue
            d, lo, hi = r
            if hi < xl[0] or lo > xl[1]:                 # nothing of this row in this segment
                continue
            ax.plot([max(lo, xl[0]), min(hi, xl[1])], [row, row], color=colour, lw=0.9, solid_capstyle='butt')
            if xl[0] <= d <= xl[1]:
                ax.scatter(d, row, s=11, color=colour, zorder=3, linewidths=0, clip_on=False)
        if xl[0] < 0 < xl[1]:
            ax.axvline(0, color='#666', lw=0.6, ls=(0, (3, 2)))
        ax.set_xlim(*xl); ax.set_ylim(-0.6, len(names) - 0.4)
        ax.tick_params(axis='y', left=False, labelleft=False)
        if k == 0:
            ax.set_xticks([0, round(xl[1] * 0.8, 3)])
        else:                                            # one tick in the middle of the second segment
            ax.set_xticks([float(f'{(xl[0] + xl[1]) / 2:.2g}')])
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
        ax.spines['left'].set_visible(False)


def perm_limits(perms):
    """x-limits of the permutation axis: [main] or [main, tail] for a broken axis."""
    rows = [r for p in perms if p is not None for r in p.itertuples()
            if not (r.delta_auroc == 0 and r.ci_lo == 0 and r.ci_hi == 0)]
    beyond = [r for r in rows if r.ci_hi > PERM_XLIM[1]]
    if not beyond:
        return [PERM_XLIM]
    lo, hi = min(r.ci_lo for r in beyond), max(r.ci_hi for r in beyond)
    pad = 0.08 * (hi - lo)
    return [PERM_XLIM, (max(lo - pad, PERM_XLIM[1]), hi + pad)]


def break_marks(ax_left, ax_right):
    """Diagonal marks on the bottom spine where the axis is broken."""
    kw = dict(color='k', clip_on=False, lw=0.6)
    d = 0.015
    for ax, x in ((ax_left, 1.0), (ax_right, 0.0)):
        w = ax.get_position().width
        dx = d * 0.18 / w
        ax.plot([x - dx, x + dx], [-0.03, 0.03], transform=ax.transAxes, **kw)


def side_labels(fig, items):
    """Vertical labels (one per axis) on one shared x, left of the longest tick label of all axes.
    Returns that x (figure fraction)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    x0 = min(t.get_window_extent(r).x0 for ax, _, _ in items for t in ax.get_yticklabels())
    x0 = fig.transFigure.inverted().transform((x0, 0))[0] - 0.012
    for ax, text, colour in items:
        pos = ax.get_position()
        fig.text(x0, pos.y0 + pos.height / 2, text, rotation=90, va='center', ha='right',
                 fontsize=FS, fontweight='bold', color=colour)
    return x0


def panel_title(ax, letter, title):
    """Title above the axes; the letter is placed later by panel_letters() on a shared x."""
    t = ax.annotate(title, xy=(0, 1), xycoords='axes fraction', xytext=(0, 6), textcoords='offset points',
                    fontsize=FS_TITLE, fontweight='bold', va='bottom', ha='left')
    PANEL_TITLES.append((t, letter, ax))


PANEL_TITLES = []


def panel_letters(fig, x_of):
    """Panel letters level with their titles; x_of(ax) gives the x (figure fraction)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for t, letter, ax in PANEL_TITLES:
        y = fig.transFigure.inverted().transform((0, t.get_window_extent(r).y0))[1]
        fig.text(x_of(ax), y, letter, fontsize=8, fontweight='bold', va='bottom', ha='left')


# Main

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    z = np.load(os.path.join(RUN_DIR, 'window_level.npz'), allow_pickle=True)
    dyn = pd.read_csv(os.path.join(RUN_DIR, 'dynamic_attribution.csv'))
    base = pd.read_csv(os.path.join(RUN_DIR, 'baseline_attribution.csv'))
    by_month = pd.read_csv(os.path.join(RUN_DIR, 'dynamic_by_month.csv'))
    share = pd.read_csv(os.path.join(RUN_DIR, 'pathway_by_month.csv'))

    def read_perm(name):
        p = os.path.join(RUN_DIR, f'permutation_{name}.csv')
        return pd.read_csv(p).set_index('item') if os.path.exists(p) else None
    perm_dyn, perm_base = read_perm('dynamic'), read_perm('baseline')

    dyn_names = [str(f) for f in z['dynamic_feature']]
    base_names = [str(f) for f in z['baseline_feature']]

    excluded = lambda f: f in EXCLUDE_PANEL_A or any(str(f).endswith(x) for x in EXCLUDE_SUFFIXES)
    long_sel = [f for f in dyn['feature'] if not excluded(f)][:LONG_TOP_N]
    base_sel = [f for f in base['feature'] if not excluded(f)][:BASE_TOP_N]
    dropped = [f for f in list(dyn['feature']) + list(base['feature']) if excluded(f)]
    temporal = [f for f in long_sel if f not in EXCLUDE_TEMPORAL
                and not any(f.endswith(x) for x in EXCLUDE_TEMPORAL_SUFFIXES)][:TEMPORAL_N]

    jd = [dyn_names.index(f) for f in long_sel]
    jb = [base_names.index(f) for f in base_sel]
    A_d, bd = z['ig_dynamic'][:, jd], z['dynamic_is_binary'][jd]
    V_d = z['val_histmean'][:, jd].copy()
    V_d[:, bd] = (V_d[:, bd] > 0).astype(V_d.dtype)          # binary: present in any month so far
    A_b, V_b, bb = z['ig_baseline'][:, jb], z['val_baseline'][:, jb], z['baseline_is_binary'][jb]

    # Layout: one set of left and right edges, so that the panels align
    L, R = 0.24, 0.86
    xlims = perm_limits([perm_dyn, perm_base])
    fig = plt.figure(figsize=(FIG_W_MM * MM, FIG_H_MM * MM))
    B0 = 0.10                                         # bottom edge of panels B and C
    topgs = fig.add_gridspec(1, 1, left=L, right=R, top=0.96, bottom=B0 + BOTTOM_HEIGHT + GAP_A_BC)
    widths = [4.2, 0.80, 0.30] if len(xlims) == 2 else [4.2, 1.0]
    top = topgs[0].subgridspec(2, len(widths), height_ratios=[len(long_sel), max(len(base_sel), 1)],
                               width_ratios=widths, hspace=0.20, wspace=0.08)
    axL = fig.add_subplot(top[0, 0]); axS = fig.add_subplot(top[1, 0], sharex=axL)
    permL = [fig.add_subplot(top[0, k], sharey=axL) for k in range(1, len(widths))]
    permS = [fig.add_subplot(top[1, k], sharey=axS, sharex=permL[k - 1]) for k in range(1, len(widths))]
    axLp, axSp = permL[0], permS[0]
    bottom = fig.add_gridspec(1, 2, left=BOTTOM_LR[0], right=BOTTOM_LR[1], top=B0 + BOTTOM_HEIGHT,
                              bottom=B0, wspace=0.22)
    axB = fig.add_subplot(bottom[0]); axC = fig.add_subplot(bottom[1])

    log = [f"Run: {RUN_DIR}"]
    rng = np.random.default_rng(0)
    beeswarm(axL, A_d, V_d, long_sel, bd, rng, log)
    beeswarm(axS, A_b, V_b, base_sel, bb, rng, log)
    forest(permL, long_sel, perm_dyn, COL_DYN, xlims)
    forest(permS, base_sel, perm_base, COL_STAT, xlims)
    plt.setp(axL.get_xticklabels(), visible=False)
    for ax in permL:
        plt.setp(ax.get_xticklabels(), visible=False)
    if len(xlims) == 2:
        for a, b in ((permL[0], permL[1]), (permS[0], permS[1])):
            a.spines['right'].set_visible(False)
            break_marks(a, b)
    panel_title(axL, PANEL_LABELS[0], 'Predictor attribution')
    axLp.set_title('Permutation\nimportance', fontsize=FS, loc='left')
    axS.set_xlabel('Integrated gradients attribution (logit)')
    # ΔAUROC label centred under all segments of the permutation axis
    fig.canvas.draw()
    r_ = fig.canvas.get_renderer()
    y_top = fig.transFigure.inverted().transform((0, axS.xaxis.label.get_window_extent(r_).y1))[1]
    x_mid = (permS[0].get_position().x0 + permS[-1].get_position().x1) / 2
    fig.text(x_mid, y_top, '\u0394AUROC (95% CI)', ha='center', va='top', fontsize=FS)
    for xpos, ha, txt in ((0.0, 'left', '\u2190 lower predicted risk'), (1.0, 'right', 'higher predicted risk \u2192')):
        axS.annotate(txt, xy=(xpos, 0), xycoords='axes fraction', xytext=(0, -24), textcoords='offset points',
                     ha=ha, va='top', fontsize=FS_SMALL, color='#555')

    pL, pS = axL.get_position(), axS.get_position()       # one colour bar for both parts of panel A
    cb_y0, cb_h = pS.y0, pL.y1 - pS.y0
    cax = fig.add_axes([R + 0.025, cb_y0, 0.011, cb_h])
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, 1)); sm.set_array([])
    cb = fig.colorbar(sm, cax=cax); cb.set_ticks([0, 1])
    cb.set_ticklabels(['low /\nabsent', 'high /\npresent']); cb.ax.tick_params(labelsize=FS_SMALL)
    cb.outline.set_linewidth(0.5)

    # Panel B
    d = by_month[(by_month['n_patients'] >= MIN_PATIENTS_PER_MONTH) & (by_month['month'] <= MAX_MONTH)]
    for i, f in enumerate(temporal):
        s = d[d['feature'] == f].sort_values('month'); c = PALETTE[i % len(PALETTE)]
        axB.plot(s['month'], s['mean_abs_ig'], color=c, lw=1.1, label=label(f))
        if s['ci_lo'].notna().any():
            axB.fill_between(s['month'], s['ci_lo'], s['ci_hi'], color=c, alpha=0.15, linewidth=0)
    axB.set_xlim(0, MAX_MONTH); axB.set_ylim(bottom=0)
    axB.set_xlabel('Month since transplantation'); axB.set_ylabel('Mean |IG|')
    panel_title(axB, PANEL_LABELS[1], 'Attribution over follow-up')
    axB.legend(fontsize=FS_SMALL, frameon=False, ncol=1, loc=LEGEND_LOC_B, handlelength=1.4,
               borderaxespad=0.3, labelspacing=0.3)

    # Panel C
    s = share[(share['n_patients'] >= MIN_PATIENTS_PER_MONTH) & (share['month'] <= MAX_MONTH)].sort_values('month')
    axC.fill_between(s['month'], 0, s['share_longitudinal'], color=COL_DYN, alpha=0.55, linewidth=0,
                     label='Longitudinal')
    axC.fill_between(s['month'], s['share_longitudinal'], 1, color=COL_STAT, alpha=0.55, linewidth=0,
                     label='Baseline')
    axC.plot(s['month'], s['share_longitudinal'], color='k', lw=0.9)
    axC.fill_between(s['month'], s['share_lo'], s['share_hi'], color='k', alpha=0.15, linewidth=0)
    axC.set_xlim(0, MAX_MONTH); axC.set_ylim(0, 1)
    axC.set_xlabel('Month since transplantation'); axC.set_ylabel('Share of output logit')
    panel_title(axC, PANEL_LABELS[2], 'Contribution of the two pathways')
    leg = axC.legend(fontsize=FS_SMALL, frameon=True, ncol=1, loc=LEGEND_LOC_C, borderaxespad=0.5,
                     handlelength=1.4, labelspacing=0.3)
    leg.get_frame().set(facecolor='white', edgecolor='none', alpha=0.85)

    x_side = side_labels(fig, [(axL, 'Longitudinal', COL_DYN), (axS, 'Baseline', COL_STAT)])
    x_left = min(x_side - 0.03, BOTTOM_LR[0] - 0.07) + 0.02
    panel_letters(fig, lambda ax: axC.get_position().x0 - 0.06 if ax is axC else x_left)

    out = os.path.join(OUTPUT_DIR, OUTFILE)
    fig.savefig(out, dpi=400, bbox_inches='tight')
    fig.savefig(os.path.splitext(out)[0] + '.svg', dpi=400, bbox_inches='tight')
    plt.close(fig)

    # Log for the caption
    log += [f"Panel A longitudinal: top {LONG_TOP_N} by mean |IG| (attribution summed over the months up to each prediction).",
            f"Panel A baseline: top {BASE_TOP_N} non-nominal baseline predictors by mean |IG|.",
            f"Excluded from panel A: {', '.join(label(f) for f in EXCLUDE_PANEL_A) or 'none'}; by suffix "
            f"{EXCLUDE_SUFFIXES}: {', '.join(label(f) for f in dropped if f not in EXCLUDE_PANEL_A) or 'none'}.",
            f"IG axis cropped to {XLIM}; points beyond it are not drawn (see 'cropped' lines, for the caption).",
            f"Permutation: drop in AUROC, 95% patient-clustered bootstrap CI, not adjusted for multiple comparisons; "
            f"axis {' | '.join(f'{a:g} to {b:.3f}' for a, b in xlims)}"
            f"{' (broken axis)' if len(xlims) == 2 else ''}; n/a = the shuffle leaves the input unchanged.",
            f"Panel B: first {TEMPORAL_N} predictors of panel A, excluding "
            f"{', '.join(label(f) for f in EXCLUDE_TEMPORAL) or 'none'} and suffixes {EXCLUDE_TEMPORAL_SUFFIXES}: "
            f"{', '.join(label(f) for f in temporal)}; months with >= {MIN_PATIENTS_PER_MONTH} patients, up to month {MAX_MONTH}.",
            '', f"{'predictor':<45}{'mean|IG|':>10}{'dAUROC':>9}{'CI':>20}{'p_holm':>9}"]
    for part, sel, tab, perm in (('Longitudinal', long_sel, dyn, perm_dyn), ('Baseline', base_sel, base, perm_base)):
        log.append(f"-- {part}")
        t = tab.set_index('feature')
        for f in sel:
            pr = perm_row(perm, f)
            if pr == 'n/a':
                log.append(f"{label(f):<45}{t.loc[f, 'mean_abs_ig']:>10.3f}   n/a (not testable by permutation)")
            elif pr is None:
                log.append(f"{label(f):<45}{t.loc[f, 'mean_abs_ig']:>10.3f}   not tested")
            else:
                r = perm.loc[f]
                log.append(f"{label(f):<45}{t.loc[f, 'mean_abs_ig']:>10.3f}{r.delta_auroc:>9.4f}"
                           f"{f'({r.ci_lo:.4f}, {r.ci_hi:.4f})':>20}{r.p_holm:>9.4f}")
    with open(os.path.join(OUTPUT_DIR, 'figure_selection_log.txt'), 'w') as fh:
        fh.write('\n'.join(log) + '\n')
    print('\n'.join(log)); print('saved', out)


if __name__ == '__main__':
    main()