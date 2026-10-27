"""Figure 8 and a reference table for the pathogen-specific models, from the outputs of evaluate_pathogens.py.

A: test AUROC (95% CI) of each pathogen-specific model over the whole follow-up.
B: ROC curves with the operating point (sensitivity >= 0.80, threshold fitted on validation).
C: test confusion matrices at that operating point, in patient-months.

Positives are the group's patient-months; negatives are all other valid patient-months.
Outputs in OUT_DIR: fig_pathogen_groups (PNG, SVG) and table_pathogen_groups (CSV, Markdown).
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'svg.fonttype': 'none',
    'pdf.fonttype': 42,
    'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
})

# Settings
EVAL_DIR = 'outputs_pathogens/eval'
OUT_DIR  = 'outputs_pathogens/report'
FORMATS  = ('png', 'svg')

# (key in the CSVs, display name, colour from the Okabe-Ito palette)
# '\n' sets the line break in panels A and C
GROUPS = [
    ('enterobacterales', 'Enterobacterales',              '#0072B2'),
    ('gram_positive',    'Gram-positive\nbacteria',       '#009E73'),
    ('gn_nonfermenters', 'Gram-negative\nnon-fermenters', '#CC79A7'),
    ('clostridium',      'Clostridium',                   '#D55E00'),
]
DOT_COLOR = '#0072B2'  # panel A
CM_CMAP   = 'Blues'  # panel C
ALL = 'All'


def metric(m, key, name):
    """Return (value, ci_lo, ci_hi, row) of a metric for a pathogen-specific model, whole follow-up."""
    r = m[(m.target == key) & (m.model == key) & (m.stratum == ALL) & (m.metric == name)]
    if r.empty:
        raise ValueError(f"{key}: no '{name}' row in metrics.csv")
    r = r.iloc[0]
    return r.value, r.ci_lo, r.ci_hi, r


def confusion(key, threshold):
    """Return labels, probabilities and the test confusion matrix at the validation threshold."""
    d = pd.read_csv(os.path.join(EVAL_DIR, f'test_ensemble_{key}.csv'))
    y, prob = d['y'].values.astype(int), d[f'p_{key}'].values
    pred = prob >= threshold
    tp, fn = int(np.sum(pred & (y == 1))), int(np.sum(~pred & (y == 1)))
    fp, tn = int(np.sum(pred & (y == 0))), int(np.sum(~pred & (y == 0)))
    return y, prob, np.array([[tp, fn], [fp, tn]])


def collect(m):
    """Return the values needed for the figure and table, one entry per group."""
    rows = []
    for key, name, color in GROUPS:
        auc, auc_lo, auc_hi, r = metric(m, key, 'AUROC')
        thr = r.thr_sens80
        spec, spec_lo, spec_hi, _ = metric(m, key, 'SPEC_AT_SENS80')
        sens = metric(m, key, 'REALIZED_SENS80')[0]
        y, prob, cm = confusion(key, thr)
        (tp, fn), (fp, tn) = cm
        # The confusion matrix must reproduce the sensitivity and specificity of metrics.csv.
        assert abs(tp / (tp + fn) - sens) < 1e-9 and abs(tn / (tn + fp) - spec) < 1e-9, key
        rows.append(dict(key=key, name=name, color=color, n_pos=int(r.n_pos),
                         auc=auc, auc_lo=auc_lo, auc_hi=auc_hi, thr=thr,
                         sens=sens, spec=spec, spec_lo=spec_lo, spec_hi=spec_hi,
                         ppv=tp / (tp + fp) if tp + fp else np.nan,
                         cm=cm, y=y, prob=prob))
    return rows


# Figure

def panel_auroc(ax, rows):
    """Draw panel A."""
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows):
        ax.errorbar(r['auc'], yi, xerr=[[r['auc'] - r['auc_lo']], [r['auc_hi'] - r['auc']]],
                    fmt='o', color=DOT_COLOR, ms=6, elinewidth=1.3, capsize=3)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['name']} (n = {r['n_pos']})" for r in rows], fontsize=7.5)
    lo = min(r['auc_lo'] for r in rows)
    ax.set_xlim(np.floor((lo - 0.02) * 20) / 20, 1.0)
    ax.set_ylim(y[-1] - 0.6, y[0] + 0.6)
    ax.set_xlabel('AUROC (95% CI)', fontsize=8)
    ax.grid(axis='x', color='#e5e5e5', lw=0.6)
    ax.set_axisbelow(True)


def panel_roc(ax, rows):
    """Draw panel B."""
    ax.plot([0, 1], [0, 1], ls='--', color='#999', lw=0.8)
    for r in rows:
        fpr, tpr, _ = roc_curve(r['y'], r['prob'])
        ax.plot(fpr, tpr, color=r['color'], lw=1.4,
                label=f"{r['name'].replace(chr(10), ' ')} ({r['auc']:.3f})")
        ax.plot(1 - r['spec'], r['sens'], 'o', ms=5, mfc='white',
                mec=r['color'], mew=1.4, zorder=3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel('1 − specificity', fontsize=8)
    ax.set_ylabel('Sensitivity', fontsize=8)
    ax.legend(fontsize=5.6, loc='lower right', frameon=False, handlelength=1.4)


def panel_cm(ax, r, show_ylabels):
    """Draw one confusion matrix of panel C."""
    cm = r['cm']
    frac = cm / cm.sum(axis=1, keepdims=True)  # row percentages
    ax.imshow(frac, cmap=CM_CMAP, vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n({100 * frac[i, j]:.0f}%)", ha='center',
                    va='center', fontsize=6.3,
                    color='white' if frac[i, j] > 0.6 else '#222')
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Pred +', 'Pred −'], fontsize=6.5)
    ax.set_yticks([0, 1])
    # Actual negative: all other patient-months, including months with other bacteria
    ax.set_yticklabels(['Actual +', 'Actual −'] if show_ylabels else ['', ''],
                       fontsize=6.5)
    ax.tick_params(length=0)
    ax.set_title(r['name'], fontsize=7, color='black')
    for s in ax.spines.values():
        s.set_visible(False)


def make_figure(rows, path_base):
    """Draw and save Figure 8."""
    fig = plt.figure(figsize=(6.6, 4.8))
    # Top row: panels A and B. Bottom row: one confusion matrix per group.
    VGAP = 0.02
    top = fig.add_gridspec(1, 2, left=0.24, right=0.98, top=0.95, bottom=0.52, wspace=0.42)
    bot = fig.add_gridspec(1, len(rows), left=0.13, right=0.98, top=0.52 - VGAP, bottom=0.02,
                           wspace=0.25)
    ax_a, ax_b = fig.add_subplot(top[0, 0]), fig.add_subplot(top[0, 1])
    panel_auroc(ax_a, rows)
    panel_roc(ax_b, rows)
    for ax in (ax_a, ax_b):
        ax.set_box_aspect(1)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=7.5)
    cms = [fig.add_subplot(bot[0, i]) for i in range(len(rows))]
    for i, (ax, r) in enumerate(zip(cms, rows)):
        panel_cm(ax, r, show_ylabels=(i == 0))

    # Panel letters
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    y_top = ax_a.get_position().y1 + 0.02
    for ax, letter in ((ax_a, 'A'), (ax_b, 'B'), (cms[0], 'C')):
        x = ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted()).x0
        y = y_top if letter != 'C' else ax.get_tightbbox(renderer).transformed(
            fig.transFigure.inverted()).y1 + 0.01
        fig.text(x, y, letter, fontsize=11, fontweight='bold', ha='left', va='bottom')
    for ext in FORMATS:
        fig.savefig(f'{path_base}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


# Reference table

def write_table(rows, out_dir):
    """Write the reference table as CSV and Markdown."""
    tab = pd.DataFrame([{
        'Pathogen group': r['name'].replace('\n', ' '), 'Test events': r['n_pos'],
        'AUROC (95% CI)': f"{r['auc']:.3f} ({r['auc_lo']:.3f}–{r['auc_hi']:.3f})",
        'Specificity at sensitivity ≥0.80 (95% CI)':
            f"{r['spec']:.3f} ({r['spec_lo']:.3f}–{r['spec_hi']:.3f})",
        'Realized sensitivity': f"{r['sens']:.3f}",
        'PPV': f"{r['ppv']:.3f}",
        'TP / FN / FP / TN': '{} / {} / {} / {}'.format(*r['cm'].ravel()),
    } for r in rows])
    tab.to_csv(os.path.join(out_dir, 'table_pathogen_groups.csv'), index=False)
    cols = list(tab.columns)
    md = ['| ' + ' | '.join(cols) + ' |', '| ' + ' | '.join('---' for _ in cols) + ' |']
    md += ['| ' + ' | '.join(str(v) for v in row) + ' |' for row in tab.values]
    with open(os.path.join(out_dir, 'table_pathogen_groups.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(md) + '\n')
    return tab


def main():
    """Build the figure and the table."""
    os.makedirs(OUT_DIR, exist_ok=True)
    m = pd.read_csv(os.path.join(EVAL_DIR, 'metrics.csv'))
    rows = collect(m)
    make_figure(rows, os.path.join(OUT_DIR, 'fig_pathogen_groups'))
    print(write_table(rows, OUT_DIR).to_string(index=False))
    print(f'\n  Saved figure and table in {OUT_DIR}/')


if __name__ == '__main__':
    main()