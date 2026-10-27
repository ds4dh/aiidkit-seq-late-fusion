"""Figure of Late-Gated discrimination by subgroup, infection type and time since transplantation.

Panel A shows AUROC forests for patient subgroups and for infection types.
Panel B shows AUROC by time since transplantation and the number of positive patient-months per bin.
Monthly bins are joined by a line; wider bins are shown as markers only.

Input: the CSV files written by stratified_bootstrap_stats.py.
Output: fig_stratification.svg and .png in OUTPUT_DIR.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Paths and settings
STRATIFIED_DIR = 'outputs_final/paper_stats/stratified'
OUTPUT_DIR     = 'outputs_final/paper_explorations/figures'
VARIANT        = 'Late-Gated'
SAVE_PNG       = True
SAVE_PDF       = False

# Colours (Okabe-Ito)
C_AUROC = '#D55E00'
C_BAR   = '#BDBDBD'
TEXT    = '#1A1A1A'
AXIS    = '#666666'
GRID    = '#ECECEC'
SHADE   = '#000000'
SHADE_A = 0.04

# AUROC axis shared by both forests
FOREST_XLIM   = (0.6, 1.0)
FOREST_XTICKS = [0.6, 0.7, 0.8, 0.9, 1.0]
OVERALL_AUROC = None

# Positions of row labels and counts, in axes fraction
LABEL_X  = -0.025
N_X      = 1.015

# Patient subgroups: (feature, header, levels)
STATIC_GROUPS = [
    ('sex',        'Sex',               ['Female', 'Male']),
    ('age_group',  'Age at Tx', ['<50', '50-64', '65+']),
    ('donor_type', 'Donor type',        ['Deceased', 'Living']),
]

# Infection types: (feature, header, levels, display names)
BACT_BLOCKS = [
    ('pathogen_gram',  'Gram class',     ['Gram-negative', 'Gram-positive'], {}),
    ('pathogen',       'Species',        ['E. coli', 'Klebsiella sp',
                                          'Enterococcus', 'Pseudomonas aeruginosa'],
        {'Klebsiella sp': 'Klebsiella', 'Pseudomonas aeruginosa': 'Pseudomonas'}),
    ('infection_site', 'Infection site', ['Urinary tract', 'Blood', 'GI', 'RT'],
     {'Urinary tract': 'Urinary tract', 'Blood': 'Bloodstream',
      'GI': 'Gastrointestinal', 'RT': 'Respiratory tract'}),
]

# Shaded bands in panel B, in months
TEMPORAL_GROUPS = [
    ('Year 1',     0,  12),
    ('Year 2',     12, 24),
    ('Years 3\u20135', 24, 60),
    ('5+ yr',      60, 10**9),
]

plt.rcParams.update({
    'svg.fonttype': 'none', 'pdf.fonttype': 42,
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
    'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9.5,
    'axes.linewidth': 0.8, 'axes.edgecolor': AXIS,
    'axes.labelcolor': TEXT, 'text.color': TEXT,
    'xtick.color': TEXT, 'ytick.color': TEXT,
    'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
    'axes.spines.top': False, 'axes.spines.right': False,
})


def _save(fig, fname):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    base = os.path.join(OUTPUT_DIR, fname)
    fig.savefig(base + '.svg', bbox_inches='tight')
    if SAVE_PDF:
        fig.savefig(base + '.pdf', bbox_inches='tight')
    if SAVE_PNG:
        fig.savefig(base + '.png', bbox_inches='tight', dpi=220)
    plt.close(fig)
    print(f"  Saved: {base}.svg" + ("/.png" if SAVE_PNG else ""))


# Rows
def _require(df, cols, fname):
    """Raise an error if a column is missing."""
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"{fname} is missing columns {missing}; got {list(df.columns)}")


def _static_rows():
    """Return the forest rows of the patient subgroups."""
    df = pd.read_csv(os.path.join(STRATIFIED_DIR, 'stratified_static.csv'))
    _require(df, ['variant', 'feature', 'stratum', 'n_pos',
                  'auroc', 'auroc_ci_low', 'auroc_ci_high'], 'stratified_static.csv')
    df = df[df['variant'] == VARIANT]
    rows = []
    for feat, header, levels in STATIC_GROUPS:
        rows.append(('header', header, None))
        sub = df[df['feature'] == feat].set_index('stratum')
        for lv in levels:
            if lv not in sub.index:
                print(f"  [warn] static level not found, skipped: {feat} / {lv}")
                continue
            r = sub.loc[lv]
            rows.append(('data', lv, dict(
                au=float(r['auroc']), aul=float(r['auroc_ci_low']),
                auh=float(r['auroc_ci_high']), npos=int(r['n_pos']))))
    return rows


def _bacteria_rows():
    """Return the forest rows of the infection types."""
    df = pd.read_csv(os.path.join(STRATIFIED_DIR, 'stratified_bacteria.csv'))
    _require(df, ['variant', 'feature', 'stratum', 'n_pos',
                  'auroc', 'auroc_ci_low', 'auroc_ci_high'], 'stratified_bacteria.csv')
    df = df[df['variant'] == VARIANT]
    rows = []
    for feat, header, levels, lab in BACT_BLOCKS:
        rows.append(('header', header, None))
        sub = df[df['feature'] == feat].set_index('stratum')
        for lv in levels:
            if lv not in sub.index:
                print(f"  [warn] bacteria level not found, skipped: {feat} / {lv}")
                continue
            r = sub.loc[lv]
            rows.append(('data', lab.get(lv, lv), dict(
                au=float(r['auroc']), aul=float(r['auroc_ci_low']),
                auh=float(r['auroc_ci_high']), npos=int(r['n_pos']))))
    return rows


def _temporal_df():
    """Return the time-bin results sorted by time."""
    df = pd.read_csv(os.path.join(STRATIFIED_DIR, 'stratified_temporal.csv'))
    _require(df, ['variant', 'stratum', 'bin_lo', 'bin_hi', 'n_pos',
                  'auroc', 'auroc_ci_low', 'auroc_ci_high'], 'stratified_temporal.csv')
    df = df[df['variant'] == VARIANT].copy()
    return df.sort_values('bin_lo').reset_index(drop=True)


def _row_y(rows):
    y, ys = 0.0, []
    for kind, _, _ in rows:
        ys.append(y)
        y -= 1.0 if kind == 'data' else 0.7
    return np.array(ys)


# Forest plots
def _draw_forest(ax, rows, ys, ymin, title, xlabel, ref=None, panel_letter=None):
    tr = ax.get_yaxis_transform()

    if ref is not None:
        ax.axvline(ref, ls='--', lw=0.9, color=AXIS, alpha=0.55, zorder=1)
        ax.text(ref, 0.58, f'overall {ref:.3f}', fontsize=6.4, color=AXIS,
                ha='center', va='bottom', style='italic', zorder=6,
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85))

    for (kind, label, p), yy in zip(rows, ys):
        if kind == 'header':
            ax.text(LABEL_X, yy, label, fontsize=10, fontweight='bold',
                    va='center', ha='right', color=TEXT, linespacing=0.95,
                    transform=tr, clip_on=False)
            continue
        ax.errorbar(p['au'], yy, xerr=[[p['au'] - p['aul']], [p['auh'] - p['au']]],
                    fmt='o', ms=4.3, color=C_AUROC, ecolor=C_AUROC,
                    elinewidth=1.1, capsize=2.3, capthick=1.0, zorder=4)
        ax.text(LABEL_X, yy, label, fontsize=7.8, va='center', ha='right',
                color=TEXT, transform=tr, clip_on=False)
        ax.text(N_X, yy, f"n={p['npos']}", fontsize=7, va='center', ha='left',
                color=AXIS, transform=tr, clip_on=False)

    ax.set_xlim(*FOREST_XLIM)
    ax.set_xticks(FOREST_XTICKS)
    ax.set_ylim(ymin - 0.9, 0.9)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', lw=0.5, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=12, fontweight='bold', loc='left', pad=12)
    if panel_letter:
        ax.annotate(panel_letter, xy=(0, 1), xycoords='axes fraction',
                    xytext=(-50, 18), textcoords='offset points',
                    fontsize=15, fontweight='bold', va='bottom', ha='left')


# Figure
def plot_figure(fname='fig_stratification'):
    srows, brows = _static_rows(), _bacteria_rows()
    sy, by = _row_y(srows), _row_y(brows)
    ymin = min(sy.min(), by.min())

    tdf = _temporal_df()
    n   = len(tdf)
    xc  = np.arange(n)
    width = (tdf['bin_hi'] - tdf['bin_lo']).values
    monthly = width <= 1.0
    labels = tdf['stratum'].astype(str).tolist()
    au, aul, auh = (tdf['auroc'].values,
                    tdf['auroc_ci_low'].values, tdf['auroc_ci_high'].values)
    npos = tdf['n_pos'].values

    fig = plt.figure(figsize=(8.8, 9.8))
    outer = fig.add_gridspec(2, 1, height_ratios=[5.4, 4.0], hspace=0.28)
    gsA = outer[0].subgridspec(1, 2, wspace=0.52)
    gsB = outer[1].subgridspec(2, 1, height_ratios=[2.9, 1.15], hspace=0.07)
    axSL = fig.add_subplot(gsA[0, 0])
    axSR = fig.add_subplot(gsA[0, 1])
    axTA = fig.add_subplot(gsB[0, 0])
    axTB = fig.add_subplot(gsB[1, 0], sharex=axTA)

    _draw_forest(axSL, srows, sy, ymin,
                 'Baseline subgroups', 'AUROC',
                 ref=OVERALL_AUROC, panel_letter='A')
    _draw_forest(axSR, brows, by, ymin,
                 'Pathogen & infection site',
                 'AUROC  (stratum positives vs all negatives)',
                 ref=OVERALL_AUROC)

    def group_shading(ax):
        for i, (_, lo, hi) in enumerate(TEMPORAL_GROUPS):
            sel = np.where((tdf['bin_lo'].values >= lo) &
                           (tdf['bin_lo'].values < hi))[0]
            if len(sel) and i % 2 == 1:
                ax.axvspan(sel.min() - 0.5, sel.max() + 0.5,
                           color=SHADE, alpha=SHADE_A, lw=0, zorder=0)

    group_shading(axTA)
    axTA.axhline(0.5, ls=':', lw=0.9, color=AXIS, zorder=1)
    axTA.annotate('chance', xy=(n - 0.5, 0.5), xytext=(-2, 2),
                  textcoords='offset points', ha='right', va='bottom',
                  fontsize=7, color=AXIS)
    seg_x, seg_y = xc[monthly], au[monthly]
    if len(seg_x) > 1:
        axTA.plot(seg_x, seg_y, '-', color=C_AUROC, lw=1.3, zorder=3)
    axTA.errorbar(xc, au, yerr=[au - aul, auh - au], fmt='o', ms=4.5,
                  color=C_AUROC, ecolor=C_AUROC, elinewidth=1.1, capsize=2.5,
                  capthick=1.0, zorder=4)
    axTA.set_ylim(0.45, 1.0)
    axTA.set_ylabel('AUROC')
    axTA.grid(axis='y', lw=0.5, color=GRID, zorder=0)
    axTA.set_axisbelow(True)
    plt.setp(axTA.get_xticklabels(), visible=False)
    axTA.set_title('Discrimination over time since transplant',
                   fontsize=12, fontweight='bold', loc='left', pad=12)
    axTA.annotate('B', xy=(0, 1), xycoords='axes fraction',
                  xytext=(-44, 18), textcoords='offset points',
                  fontsize=15, fontweight='bold', va='bottom', ha='left')

    tr = axTA.get_xaxis_transform()
    for name, lo, hi in TEMPORAL_GROUPS:
        sel = np.where((tdf['bin_lo'].values >= lo) &
                       (tdf['bin_lo'].values < hi))[0]
        if len(sel):
            axTA.text(sel.mean(), 0.96, name, transform=tr, ha='center',
                      va='top', fontsize=8, color=AXIS, fontstyle='italic')

    group_shading(axTB)
    axTB.bar(xc, npos, width=0.72, color=C_BAR, edgecolor='none', zorder=2)
    for xi, v in zip(xc, npos):
        axTB.text(xi, v, str(int(v)), ha='center', va='bottom',
                  fontsize=6.2, color=AXIS)
    axTB.set_ylabel('N pos.', fontsize=8.5)
    axTB.set_ylim(0, npos.max() * 1.28)
    axTB.grid(axis='y', lw=0.5, color=GRID, zorder=0)
    axTB.set_axisbelow(True)
    axTB.set_xticks(xc)
    axTB.set_xticklabels(labels, rotation=55, ha='right', fontsize=7.2)
    axTB.set_xlabel('Month since transplant')
    axTB.set_xlim(-0.7, n - 0.3)

    fig.align_ylabels([axTA, axTB])
    _save(fig, fname)


def main():
    print(f"\n Stratification figure ({VARIANT}) -> {OUTPUT_DIR}\n")
    plot_figure()
    print("\n  Done.\n")


if __name__ == '__main__':
    main()