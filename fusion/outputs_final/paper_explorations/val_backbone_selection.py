"""Selection of the recurrent cell (RNN, LSTM or GRU) on the validation set.

For each model, the validation AUROC of the ten seeds at hidden size 64, without the log error-ratio,
is compared between cells with paired Wilcoxon tests on the same seeds.
Only validation predictions are used.

Outputs in OUT_DIR: val_auroc_per_seed.csv, val_auroc_summary.csv, val_backbone_comparison.csv.
"""

import os
import re
import glob
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import wilcoxon

warnings.filterwarnings('ignore')

# Settings

BASE_DIR = 'outputs_final'

# Hidden size 64, without the log error-ratio
SUBDIR_TMPL  = 'seq_{arch}'
HIDDEN_SIZE  = 64
ARCHS        = ['rnn', 'lstm', 'gru']
VARIANTS     = ['Concat-seq', 'D-seq', 'Late-Gated', 'Late-Linear']

OUT_DIR = os.path.join('outputs_final/paper_explorations',
                       'backbone_selection')
ALPHA   = 0.05  # significance level


# Helpers

def _parse_seed(fname):
    """Extract integer seed from 'Concat-seq_h64_seed0_val.csv'."""
    m = re.search(r'_seed(\d+)_val\.csv$', fname)
    return int(m.group(1)) if m else None


def _val_auroc(csv_path):
    """Return the AUROC of a validation predictions file."""
    df = pd.read_csv(csv_path)
    return roc_auc_score(df['y_true'].values, df['y_prob'].values)


# Validation AUROC per model, cell and seed

def collect_val_aurocs():
    """Return the validation AUROC per cell, model and seed at hidden size 64."""
    rows = []
    for arch in ARCHS:
        pred_dir = os.path.join(
            BASE_DIR, SUBDIR_TMPL.format(arch=arch), 'predictions')
        if not os.path.isdir(pred_dir):
            print(f"  [skip] not found: {pred_dir}")
            continue
        for variant in VARIANTS:
            pattern = os.path.join(
                pred_dir, f'{variant}_h{HIDDEN_SIZE}_seed*_val.csv')
            files = sorted(glob.glob(pattern))
            if not files:
                print(f"  [warn] no val files: {arch}/{variant}/h{HIDDEN_SIZE}")
                continue
            for path in files:
                seed = _parse_seed(os.path.basename(path))
                if seed is None:
                    continue
                try:
                    auroc = _val_auroc(path)
                except Exception as e:
                    print(f"  [warn] {path}: {e}")
                    continue
                rows.append(dict(
                    arch=arch, variant=variant, seed=seed, val_auroc=auroc,
                ))
    return pd.DataFrame(rows)


# Mean and SD across seeds

def aggregate(df_long):
    """Return the mean and SD of the validation AUROC across seeds."""
    g = df_long.groupby(['variant', 'arch'])['val_auroc']
    out = g.agg(
        val_auroc_mean='mean',
        val_auroc_std=lambda x: x.std(ddof=1) if len(x) > 1 else 0.0,
        n_seeds='count',
    ).reset_index()
    return out.sort_values(['variant', 'arch'])


# Paired Wilcoxon tests between cells, within each model

def paired_backbone_tests(df_long):
    """Return paired Wilcoxon tests for every pair of cells within each model."""
    rows = []
    for variant, g in df_long.groupby('variant'):
        # seeds present for all cells
        piv = g.pivot(index='seed', columns='arch', values='val_auroc')
        piv = piv.dropna(how='any')
        n = len(piv)
        if n < 2:
            continue
        archs = sorted(piv.columns)
        for i in range(len(archs)):
            for j in range(i + 1, len(archs)):
                a, b = archs[i], archs[j]
                diff = piv[b] - piv[a]  # positive if b is better
                mean_diff = float(diff.mean())
                wins_b = int((diff > 0).sum())
                wins_a = int((diff < 0).sum())
                ties   = int((diff == 0).sum())

                # Paired Wilcoxon signed-rank test
                if (diff == 0).all():
                    p = 1.0
                else:
                    try:
                        _, p = wilcoxon(piv[b], piv[a], zero_method='pratt')
                    except ValueError:
                        p = float('nan')

                if not np.isnan(p) and p < ALPHA:
                    winner = b if mean_diff > 0 else a
                    verdict = f'{winner} wins (p={p:.3g})'
                else:
                    verdict = 'no clear winner'

                rows.append(dict(
                    variant=variant, arch_a=a, arch_b=b, n_pairs=n,
                    mean_auroc_diff_b_minus_a=mean_diff,
                    wins_arch_b=wins_b, wins_arch_a=wins_a, ties=ties,
                    wilcoxon_p=p, verdict=verdict,
                ))
    return pd.DataFrame(rows)


# Main

def main():
    """Compute, save and print the comparisons."""
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f"Scanning predictions under {BASE_DIR} (no_llr, h={HIDDEN_SIZE}) ...")
    df_long = collect_val_aurocs()
    if df_long.empty:
        print("No val prediction files found. Check BASE_DIR.")
        return
    print(f"  Collected {len(df_long)} (variant, arch, seed) rows.\n")

    per_seed_path = os.path.join(OUT_DIR, 'val_auroc_per_seed.csv')
    df_long.to_csv(per_seed_path, index=False)

    summary = aggregate(df_long)
    summary_path = os.path.join(OUT_DIR, 'val_auroc_summary.csv')
    summary.to_csv(summary_path, index=False, float_format='%.6f')

    comparison = paired_backbone_tests(df_long)
    comp_path = os.path.join(OUT_DIR, 'val_backbone_comparison.csv')
    comparison.to_csv(comp_path, index=False, float_format='%.6f')

    # Print
    print("=" * 78)
    print(f"  VAL AUROC summary (mean ± std across seeds, h={HIDDEN_SIZE}, no_llr)")
    print("=" * 78)
    disp = summary.copy()
    disp['val_auroc'] = disp.apply(
        lambda r: f"{r['val_auroc_mean']:.4f} ± {r['val_auroc_std']:.4f} "
                  f"(n={int(r['n_seeds'])})", axis=1)
    print(disp[['variant', 'arch', 'val_auroc']].to_string(index=False))

    print()
    print("=" * 78)
    print("  Paired backbone comparisons (Wilcoxon on aligned seeds)")
    print("=" * 78)
    if comparison.empty:
        print("  (no comparisons computed)")
    else:
        cols = ['variant', 'arch_a', 'arch_b', 'n_pairs',
                'mean_auroc_diff_b_minus_a', 'wins_arch_b', 'wins_arch_a',
                'wilcoxon_p', 'verdict']
        print(comparison[cols].to_string(index=False))

    print()
    print("─" * 78)
    print(f"Wrote: {per_seed_path}")
    print(f"Wrote: {summary_path}")
    print(f"Wrote: {comp_path}")
    print()
    print("Note: with only 10 paired seeds, the smallest exact Wilcoxon")
    print("p-value is ≈ 0.002. A 'no clear winner' verdict does NOT mean")
    print("the backbones are equivalent — only that 10 seeds cannot")
    print("distinguish them. Inspect mean_auroc_diff_b_minus_a alongside,")
    print("and remember that seed-level differences below ~0.005 are below")
    print("the typical patient-level bootstrap SE on this cohort.")


if __name__ == '__main__':
    main()