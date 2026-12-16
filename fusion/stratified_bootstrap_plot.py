"""Figures of the subgroup analysis, drawn from the outputs of stratified_bootstrap_stats.py.

  fig_stratification_main      figure 5: AUROC by sex, age and donor type (A) and by center and
                               infection site (B)
  fig_stratification_temporal  appendix figure 2: AUROC by month since transplantation, with the
                               number of positive patient-months per bin
  fig_stratification_pathogen  appendix figure 4: AUROC by Gram class and pathogen

Rows show the AUROC with its 95% bootstrap CI; n = positive patient-months. Files are saved as .svg and .png.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Settings
STRATIFIED_DIR = 'outputs_final/paper_stats/stratified'
OUTPUT_DIR = 'outputs_final/paper_explorations/figures'
VARIANT = 'Late-Gated'

# Okabe-Ito
C_AUROC = '#D55E00'   # vermillion — AUROC
C_BAR   = '#BDBDBD'   # grey — positives bar
TEXT    = '#1A1A1A'
AXIS    = '#666666'
GRID    = '#ECECEC'
SHADE   = '#000000'
SHADE_A = 0.04

LABEL_X = -0.025              # row labels (axes fraction, right-aligned)
N_X     = 1.015               # n= annotation (axes fraction, left-aligned)
ROW_IN  = 0.255               # inches per forest row

SITE_LABELS = {'Blood': 'Bloodstream', 'GI': 'Gastrointestinal', 'RT': 'Respiratory tract'}

# Block = (source CSV, feature, header, levels | None = all in CSV | 'auto', labels)
MAIN_LEFT = [
    ('static', 'sex',        'Sex',        ['Female', 'Male'], {}),
    ('static', 'age_group',  'Age at Tx',  ['<50', '50-64', '65+'], {}),
    ('static', 'donor_type', 'Donor type', ['Deceased', 'Living'], {}),
]
MAIN_RIGHT = [
    ('static',   'procedure_provider', 'Tx center', None, {}),
    ('bacteria', 'infection_site', 'Infection site',
     ['Urinary tract', 'Blood', 'GI', 'RT'], SITE_LABELS),
]
MAIN_TITLES   = ('Recipient and donor', 'Center and infection site')
MAIN_XLIM     = (0.6, 1.0)
MAIN_XTICKS   = [0.6, 0.7, 0.8, 0.9, 1.0]
MAIN_SHOW_PATIENTS = False    # True: 'n=373 (164 pts)' instead of 'n=373'

# Pathogen figure
SPECIES_MIN      = 30          # pathogens with at least this many positive patient-months
SPECIES_EXCLUDE  = {'Missing'}
SPECIES_ORDER = ['E. coli', 'Klebsiella sp', 'Pseudomonas aeruginosa', 'Enterobacter',
                 'Other enterobacteria', 'Enterococcus', 'Staph aureus',
                 'St. coagulase negative', 'Streptococcus sp', 'Other bacteria']
SPECIES_LABELS = {'Klebsiella sp': 'Klebsiella', 'Pseudomonas aeruginosa': 'Pseudomonas',
                  'Staph aureus': 'S. aureus'}
PATHOGEN_BLOCKS = [
    ('bacteria', 'pathogen_gram', 'Gram class', ['Gram-negative', 'Gram-positive'], {}),
    ('bacteria', 'pathogen',      'Pathogen',   'auto', SPECIES_LABELS),
]
PATHOGEN_TITLE  = 'Bacterial infection model by pathogen'
PATHOGEN_XLABEL = 'AUROC  (pathogen positives vs all negatives)'
PATHOGEN_XLIM   = (0.5, 1.0)
PATHOGEN_XTICKS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
PATHOGEN_SHOW_PATIENTS = True

# Temporal figure: shaded periods (months)
TEMPORAL_GROUPS = [
    ('Year 1',          0,  12),
    ('Year 2',          12, 24),
    ('Years 3\u20135',  24, 60),
    ('5+ yr',           60, 10**9),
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


def _read(name):
    df = pd.read_csv(os.path.join(STRATIFIED_DIR, f'stratified_{name}.csv'))
    return df[df['variant'] == VARIANT].copy()


def _save(fig, fname):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    base = os.path.join(OUTPUT_DIR, fname)
    fig.savefig(base + '.svg', bbox_inches='tight')
    fig.savefig(base + '.png', bbox_inches='tight', dpi=220)
    plt.close(fig)
    print(f"  Saved: {base}.svg/.png")


def _panel_letter(fig, ax, letter):
    """Panel letter at the left edge of the row labels, level with the title."""
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    x0 = ax.get_tightbbox(r).transformed(inv).x0
    y0 = ax.title.get_window_extent(r).transformed(inv).y0
    fig.text(x0, y0, letter, fontsize=15, fontweight='bold', ha='left', va='bottom')


# Forest rows

N_PAT_COL = {'static': 'n_patients', 'bacteria': 'n_pos_patients'}


def _select_species(sub):
    keep = sub[(sub['n_pos'] >= SPECIES_MIN) & ~sub.index.isin(SPECIES_EXCLUDE)]
    rank = {s: i for i, s in enumerate(SPECIES_ORDER)}
    return sorted(keep.index, key=lambda s: (rank.get(s, len(rank)),
                                             -keep.loc[s, 'n_pos_patients']))


def _block_rows(blocks, data):
    rows = []
    for src, feat, header, levels, labels in blocks:
        sub = data[src][data[src]['feature'] == feat].set_index('stratum')
        if levels is None:
            levels = list(sub.index)
        elif levels == 'auto':
            levels = _select_species(sub)
        rows.append(('header', header, None))
        for lv in levels:
            if lv not in sub.index:
                print(f"  [warn] not in CSV, skipped: {feat} / {lv}")
                continue
            r = sub.loc[lv]
            rows.append(('data', labels.get(lv, lv),
                         dict(au=r['auroc'], aul=r['auroc_ci_low'], auh=r['auroc_ci_high'],
                              npos=int(r['n_pos']), npat=int(r[N_PAT_COL[src]]))))
    return rows


def _row_y(rows):
    y, ys = 0.0, []
    for kind, _, _ in rows:
        ys.append(y)
        y -= 1.0 if kind == 'data' else 0.7
    return np.array(ys)


def _span(rows):
    return 0.9 - (_row_y(rows).min() - 0.9)


def _draw_forest(ax, rows, title, xlabel, xlim, xticks, show_patients):
    ys = _row_y(rows)
    tr = ax.get_yaxis_transform()
    for (kind, label, p), yy in zip(rows, ys):
        if kind == 'header':
            ax.text(LABEL_X, yy, label, fontsize=10, fontweight='bold',
                    va='center', ha='right', color=TEXT, transform=tr, clip_on=False)
            continue
        if p['aul'] < xlim[0] or p['auh'] > xlim[1]:
            print(f"  [warn] CI of '{label}' extends beyond x-limits {xlim}")
        ax.errorbar(p['au'], yy, xerr=[[p['au'] - p['aul']], [p['auh'] - p['au']]],
                    fmt='o', ms=4.3, color=C_AUROC, ecolor=C_AUROC,
                    elinewidth=1.1, capsize=2.3, capthick=1.0, zorder=4)
        ax.text(LABEL_X, yy, label, fontsize=7.8, va='center', ha='right',
                color=TEXT, transform=tr, clip_on=False)
        n_txt = f"n={p['npos']} ({p['npat']} pts)" if show_patients else f"n={p['npos']}"
        ax.text(N_X, yy, n_txt, fontsize=7, va='center', ha='left',
                color=AXIS, transform=tr, clip_on=False)

    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_ylim(ys.min() - 0.9, 0.9)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', lw=0.5, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=12, fontweight='bold', loc='left', pad=12)


# Figure 5

def plot_main(data, fname='fig_stratification_main'):
    lrows, rrows = _block_rows(MAIN_LEFT, data), _block_rows(MAIN_RIGHT, data)
    span = (_span(lrows) + _span(rrows)) / 2     # same height for both forests
    fig = plt.figure(figsize=(8.8, span * ROW_IN + 1.3))
    gs = fig.add_gridspec(1, 2, wspace=0.68)
    axL, axR = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    for ax, rows, title in ((axL, lrows, MAIN_TITLES[0]), (axR, rrows, MAIN_TITLES[1])):
        _draw_forest(ax, rows, title, 'AUROC', MAIN_XLIM, MAIN_XTICKS, MAIN_SHOW_PATIENTS)
    _panel_letter(fig, axL, 'A')
    _panel_letter(fig, axR, 'B')
    _save(fig, fname)


# Appendix figure 4

def plot_pathogen(data, fname='fig_stratification_pathogen'):
    rows = _block_rows(PATHOGEN_BLOCKS, data)
    fig, ax = plt.subplots(figsize=(4.6, _span(rows) * ROW_IN + 1.3))
    _draw_forest(ax, rows, PATHOGEN_TITLE, PATHOGEN_XLABEL, PATHOGEN_XLIM,
                 PATHOGEN_XTICKS, PATHOGEN_SHOW_PATIENTS)
    _save(fig, fname)


# Appendix figure 2

def plot_temporal(data, fname='fig_stratification_temporal'):
    tdf = data['temporal'].sort_values('bin_lo').reset_index(drop=True)
    n = len(tdf)
    xc = np.arange(n)
    monthly = (tdf['bin_hi'] - tdf['bin_lo']).values <= 1
    labels = tdf['stratum'].astype(str).tolist()
    au, aul, auh = tdf['auroc'].values, tdf['auroc_ci_low'].values, tdf['auroc_ci_high'].values
    npos = tdf['n_pos'].values
    lo_vals = tdf['bin_lo'].values

    fig = plt.figure(figsize=(8.8, 4.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[2.9, 1.15], hspace=0.07)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[1, 0], sharex=axA)

    def shading(ax):
        for i, (_, lo, hi) in enumerate(TEMPORAL_GROUPS):
            sel = np.where((lo_vals >= lo) & (lo_vals < hi))[0]
            if len(sel) and i % 2 == 1:
                ax.axvspan(sel.min() - 0.5, sel.max() + 0.5,
                           color=SHADE, alpha=SHADE_A, lw=0, zorder=0)

    shading(axA)
    axA.axhline(0.5, ls=':', lw=0.9, color=AXIS, zorder=1)
    axA.annotate('chance', xy=(n - 0.5, 0.5), xytext=(-2, 2), textcoords='offset points',
                 ha='right', va='bottom', fontsize=7, color=AXIS)
    if monthly.sum() > 1:
        axA.plot(xc[monthly], au[monthly], '-', color=C_AUROC, lw=1.3, zorder=3)
    axA.errorbar(xc, au, yerr=[au - aul, auh - au], fmt='o', ms=4.5,
                 color=C_AUROC, ecolor=C_AUROC, elinewidth=1.1, capsize=2.5,
                 capthick=1.0, zorder=4)
    axA.set_ylim(0.45, 1.0)
    axA.set_ylabel('AUROC')
    axA.grid(axis='y', lw=0.5, color=GRID, zorder=0)
    axA.set_axisbelow(True)
    plt.setp(axA.get_xticklabels(), visible=False)
    axA.set_title('Discrimination over time since transplant',
                  fontsize=12, fontweight='bold', loc='left', pad=12)
    tr = axA.get_xaxis_transform()
    for name, lo, hi in TEMPORAL_GROUPS:
        sel = np.where((lo_vals >= lo) & (lo_vals < hi))[0]
        if len(sel):
            axA.text(sel.mean(), 0.96, name, transform=tr, ha='center', va='top',
                     fontsize=8, color=AXIS, fontstyle='italic')

    shading(axB)
    axB.bar(xc, npos, width=0.72, color=C_BAR, edgecolor='none', zorder=2)
    for xi, v in zip(xc, npos):
        axB.text(xi, v, str(int(v)), ha='center', va='bottom', fontsize=6.2, color=AXIS)
    axB.set_ylabel('N pos.', fontsize=8.5)
    axB.set_ylim(0, npos.max() * 1.28)
    axB.grid(axis='y', lw=0.5, color=GRID, zorder=0)
    axB.set_axisbelow(True)
    axB.set_xticks(xc)
    axB.set_xticklabels(labels, rotation=55, ha='right', fontsize=7.2)
    axB.set_xlabel('Month since transplant')
    axB.set_xlim(-0.7, n - 0.3)

    fig.align_ylabels([axA, axB])
    _save(fig, fname)


if __name__ == '__main__':
    print(f"\n  Subgroup figures ({VARIANT}) -> {OUTPUT_DIR}")
    data = {k: _read(k) for k in ('static', 'bacteria', 'temporal')}
    plot_main(data)
    plot_pathogen(data)
    plot_temporal(data)