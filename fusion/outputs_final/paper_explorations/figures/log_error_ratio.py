"""Figure 7: effect of the log error-ratio.

A: test AUROC of each recurrent model without the log error-ratio and the increment with it.
   Error bars are the 95% CI of the increment from the paired bootstrap (statistical_test.py, family B).
   The y-axis is truncated.
B: the five longitudinal predictors with the largest mean absolute attribution
   in Late-Gated trained with the log error-ratio (attribution_compute.py with USE_LLR = True).

The change in specificity at sensitivity >= 0.80 is printed, not plotted.
Inputs: paired_tests_llr_ablation.csv, all_models_descriptive.csv and attribution_per_feature.csv.
Output: SVG and PNG.
"""

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'svg.fonttype': 'none',
    'pdf.fonttype': 42,
    'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
})

C_BASE  = '#56B4E9'  # base model
C_INCR  = '#D55E00'  # log error-ratio
C_OTHER = '#56B4E9'  # other longitudinal predictors
C_INK   = '#333333'

ARCH_ORDER = ['Concat-seq', 'D-seq', 'Late-Linear', 'Late-Gated']
DISPLAY = {'Concat-seq': 'GRU-Naïve', 'D-seq': 'GRU-Dyn'}  # manuscript names

# Display names of the predictors in attribution_per_feature.csv
LABELS = {
    'Log-error ratio': 'Log error-ratio',
    'Lab_Creatinine (\u00b5mol/l)_Last30d_mean': 'Creatinine',
    'MedCat_immunosuppression_Last30d': 'Immunosuppression',
    'Inf_Bacteria_Last30d': 'Recent bacterial infection',
    'Idx_eGFR (mL/min/1.73m\u00b2)_Last30d_mean': 'eGFR',
    'Med_Antibiotic prophylaxis_Last30d': 'Antibiotic prophylaxis',
    'Vital_Transplant age (days)_Current': 'Transplant age',
    'MedCat_other_Last30d': 'Other medication',
}

EXCLUDE_SUBSTRINGS = ()

LLR_NAME = 'Log-error ratio'
TOP_N = 5
Y_LO, Y_HI = 0.800, 0.845  # truncated y-axis
WIDTH_MM, HEIGHT_MM = 170, 68
OUT = 'log_error_ratio'


def mm(x):
    """Convert millimetres to inches."""
    return x / 25.4


def star(p):
    """Return the significance marker of a p-value."""
    return ('***' if p < 0.001 else '**' if p < 0.01 else
            '*' if p < 0.05 else 'n.s.')


def load_panel_a(ablation_path, descriptive_path):
    """Return base AUROC, increment, CI and p-value of each model."""
    ab = pd.read_csv(ablation_path).set_index('architecture')
    de = pd.read_csv(descriptive_path).set_index('model')
    missing = [a for a in ARCH_ORDER if a not in ab.index or a not in de.index]
    if missing:
        raise SystemExit(f'missing architectures: {missing}')
    rows = []
    for a in ARCH_ORDER:
        base = float(de.loc[a, 'auroc'])
        r = ab.loc[a]
        rows.append(dict(arch=a, base=base, delta=float(r['dAUROC']),
                         lo=float(r['dAUROC_ci_low']), hi=float(r['dAUROC_ci_high']),
                         p=float(r['dAUROC_boot_p']),
                         dspec=float(r['dSpec80']),
                         dspec_lo=float(r['dSpec80_ci_low']),
                         dspec_hi=float(r['dSpec80_ci_high']),
                         dspec_p=float(r['dSpec80_boot_p'])))
    df = pd.DataFrame(rows)
    df['total'] = df['base'] + df['delta']
    # The AUROC with the log error-ratio must equal base + increment.
    for a in ARCH_ORDER:
        key = a + '+LLR'
        if key in de.index:
            got = float(de.loc[key, 'auroc'])
            exp = float(df.loc[df.arch == a, 'total'].iloc[0])
            if abs(got - exp) > 1e-6:
                raise SystemExit(
                    f'{a}: base+delta={exp:.6f} but descriptive {key}={got:.6f}')
    return df


def load_panel_b(attrib_path, top_n=TOP_N):
    """Return the top_n longitudinal predictors by mean absolute attribution."""
    df = pd.read_csv(attrib_path)
    dy = df[df['modality'] == 'dynamic'].copy()
    keep = ~dy['feature'].astype(str).apply(
        lambda s: any(x in s for x in EXCLUDE_SUBSTRINGS))
    dy = dy[keep].sort_values('mean_abs_ig', ascending=False).head(top_n)
    unmapped = [f for f in dy['feature'] if f not in LABELS]
    if unmapped:
        print('  [warn] no display label for:', unmapped)
    dy['label'] = [LABELS.get(f, str(f).replace('_', ' ')) for f in dy['feature']]
    return dy.iloc[::-1]


def panel_a(ax, d):
    """Draw panel A."""
    x = np.arange(len(d))
    bw = 0.62
    ax.bar(x, d['base'] - Y_LO, bottom=Y_LO, width=bw, color=C_BASE,
           edgecolor='white', linewidth=0.4, label='Base architecture')
    ax.bar(x, d['delta'], bottom=d['base'], width=bw, color=C_INCR,
           edgecolor='white', linewidth=0.4, label='+ Log-error ratio')
    yerr = np.vstack([d['delta'] - d['lo'], d['hi'] - d['delta']])
    ax.errorbar(x, d['total'], yerr=yerr, fmt='none', ecolor=C_INK,
                elinewidth=0.8, capsize=2.2, capthick=0.8, zorder=5)
    cap_top = d['total'] + (d['hi'] - d['delta'])
    for xi, top, dl, p in zip(x, cap_top, d['delta'], d['p']):
        ax.text(xi, top + 0.0009, f'+{dl:.3f} {star(p)}', ha='center',
                va='bottom', fontsize=6.6, color=C_INK)
    ax.set_ylim(Y_LO, Y_HI)
    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY.get(a, a) for a in d['arch']], fontsize=7.5)
    ax.tick_params(axis='y', labelsize=7)
    ax.set_ylabel('AUROC', fontsize=7.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(fontsize=6.8, frameon=False, loc='lower left',
              bbox_to_anchor=(0.0, 0.90), ncol=2, handlelength=1.1,
              borderaxespad=0.0, columnspacing=1.2)
    ax.margins(x=0.06)
    ax.set_title('A', loc='left', fontsize=10, fontweight='bold')


def panel_b(ax, dy):
    """Draw panel B."""
    y = np.arange(len(dy))
    colours = [C_INCR if f == LLR_NAME else C_OTHER for f in dy['feature']]
    xerr = np.vstack([np.clip(dy['mean_abs_ig'] - dy['ci_lo'], 0, None),
                      np.clip(dy['ci_hi'] - dy['mean_abs_ig'], 0, None)])
    ax.barh(y, dy['mean_abs_ig'], color=colours, height=0.6,
            xerr=xerr, error_kw=dict(ecolor=C_INK, lw=0.8, capsize=2))
    ax.set_yticks(y)
    ax.set_yticklabels(dy['label'], fontsize=7.5)
    ax.set_ylim(-0.55, len(dy) - 0.45)
    ax.set_xlim(0, float(dy['ci_hi'].max()) * 1.06)
    ax.set_xlabel('Mean |Integrated Gradients|', fontsize=7.5)
    ax.tick_params(axis='x', labelsize=7)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_title('B', loc='left', fontsize=10, fontweight='bold')


def main():
    """Draw and save the figure and print the values."""
    ablation = '../../../outputs_final/paper_stats/paired_tests_llr_ablation.csv'
    descriptive = '../../../outputs_final/paper_stats/all_models_descriptive.csv'
    attrib = '../../../outputs_final/attribution_results_compute_perm_500_llr/attribution_per_feature.csv'
    out = OUT
    d = load_panel_a(ablation, descriptive)
    dy = load_panel_b(attrib)

    fig, (axA, axB) = plt.subplots(
        1, 2, figsize=(mm(WIDTH_MM), mm(HEIGHT_MM)),
        gridspec_kw={'width_ratios': [1.0, 1.05]})
    panel_a(axA, d)
    panel_b(axB, dy)
    fig.subplots_adjust(left=0.085, right=0.995, top=0.90, bottom=0.16, wspace=0.55)

    for ext, kw in (('svg', {}), ('png', {'dpi': 300})):
        fig.savefig(f'{out}.{ext}', bbox_inches='tight', **kw)
    print('wrote', out + '.svg / .png')

    print('\nPanel A (AUROC):')
    for _, r in d.iterrows():
        print(f"  {r['arch']:<12} base {r['base']:.4f} -> {r['total']:.4f}  "
              f"delta {r['delta']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] p={r['p']:.4f}")
    print('\nSpecificity at sensitivity >= 0.80 (TEXT ONLY, not plotted):')
    for _, r in d.iterrows():
        print(f"  {r['arch']:<12} delta {r['dspec']:+.4f} "
              f"[{r['dspec_lo']:+.4f}, {r['dspec_hi']:+.4f}] p={r['dspec_p']:.4f}")
    print('\nPanel B (mean |IG|, dynamic channels, Late-Gated+LLR):')
    for _, r in dy.iloc[::-1].iterrows():
        print(f"  {r['label']:<30} {r['mean_abs_ig']:.3f} "
              f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]")


if __name__ == '__main__':
    main()