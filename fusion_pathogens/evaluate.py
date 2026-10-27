"""Per-seed evaluation of saved predictions.

Thresholds are selected on validation predictions and applied to test predictions.
Results are averaged across seeds and written to results_table.csv and results_per_seed.csv.

Usage:
  python evaluate.py --predictions <config>_seed<N>.csv --val_predictions <config>_seed<N>_val.csv
  python evaluate.py --predictions_dir <dir>/predictions [--config <config>] [--output_dir <dir>]
"""

import argparse
import sys
import os
import re
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from metrics import find_best_threshold, find_threshold_at_sensitivity, compute_metrics

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
from fusion_config import HIDDEN_SIZES, ARCH_REGISTRY

# Hidden size of the models shown in the main comparison plots.
HIDDEN_SIZE = HIDDEN_SIZES[0]

FOCUS_OP = 'sens80'   # 'spec90' or 'sens80'
FOCUS_SENS_COL = f'Sens_at_{FOCUS_OP}'
FOCUS_SPEC_COL = f'Spec_at_{FOCUS_OP}'

# Names of the recurrent models in fusion_config.ARCH_REGISTRY.
_ALL_SEQ_CONFIGS = {entry[0] for entry in ARCH_REGISTRY}


def evaluate_single(df_test, df_val, name='prediction'):
    """Compute test metrics at two operating points selected on validation.

    spec90: highest sensitivity at specificity >= 0.90.
    sens80: highest specificity at sensitivity >= 0.80.
    """
    yv = df_val['y_true'].values
    pv = df_val['y_prob'].values
    yt = df_test['y_true'].values
    pt = df_test['y_prob'].values

    thr_spec = find_best_threshold(yv, pv)
    res = compute_metrics(yt, pt, thr_spec, name, op_point='spec90')

    thr_sens = find_threshold_at_sensitivity(yv, pv)
    res_alt = compute_metrics(yt, pt, thr_sens, name + ' [sens80]',
                              op_point='sens80')

    res['Sens_at_sens80'] = res_alt['Sens_at_sens80']
    res['Spec_at_sens80'] = res_alt['Spec_at_sens80']
    res['Thr_sens80']     = res_alt['Thr_sens80']

    return res


def _infer_val_path(test_path):
    """Return the validation file of a test predictions file, or None if it does not exist."""
    base, ext = os.path.splitext(test_path)
    val_path = base + '_val' + ext
    return val_path if os.path.exists(val_path) else None


def _discover_configs(predictions_dir):
    """Return the sorted config names of the files <config>_seed<N>.csv in a directory."""
    all_files = glob.glob(os.path.join(predictions_dir, '*_seed*.csv'))
    test_files = [f for f in all_files if not f.endswith('_val.csv')]
    configs = set()
    for f in test_files:
        basename = os.path.basename(f)
        m = re.match(r'^(.+)_seed\d+\.csv$', basename)
        if m:
            configs.add(m.group(1))
    return sorted(configs)


def _load_config_files(predictions_dir, config_name):
    """Return the test and validation predictions of all seeds, or (None, None) if missing."""
    pattern = os.path.join(predictions_dir, f'{config_name}_seed*.csv')
    all_files = sorted(glob.glob(pattern))
    test_files = [f for f in all_files if not f.endswith('_val.csv')]
    if not test_files:
        return None, None

    val_files = []
    for tf in test_files:
        vf = _infer_val_path(tf)
        if vf is None:
            print(f"  WARNING: No val file found for {tf}, skipping config {config_name}")
            return None, None
        val_files.append(vf)

    test_dfs = [pd.read_csv(f) for f in test_files]
    val_dfs = [pd.read_csv(f) for f in val_files]
    return test_dfs, val_dfs


def _aggregate_seeds(per_seed_results, config_name, hidden_size=None):
    """Return the mean and standard deviation (ddof=1) of each metric across seeds."""
    metric_keys = ['AUROC', 'AUPRC', 'Brier', 'ECE',
                   'Sens_at_spec90', 'Spec_at_spec90', 'Thr_spec90',
                   'Sens_at_sens80', 'Spec_at_sens80', 'Thr_sens80']
    agg = {'config': config_name}
    if hidden_size is not None:
        agg['hidden_size'] = hidden_size
        agg['name'] = f'{config_name}(h={hidden_size})'
    else:
        agg['name'] = config_name

    for k in metric_keys:
        vals = [r[k] for r in per_seed_results if k in r]
        if vals:
            agg[k] = float(np.mean(vals))
            agg[f'{k}_std'] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return agg


def _evaluate_config(config_name, test_dfs, val_dfs):
    """Evaluate one config across seeds.

    The hidden size is read from a '_h<size>' suffix of the config name.
    Returns the aggregated metrics, the per-seed metrics and the predictions of the best seed.
    """
    base_config, parsed_hs = _parse_config_name(config_name)

    per_seed = []
    best_auroc = -1
    best_cal = None

    for i, (df_test, df_val) in enumerate(zip(test_dfs, val_dfs)):
        seed = df_test['seed'].iloc[0] if 'seed' in df_test.columns else i
        r = evaluate_single(df_test, df_val, name=f'{config_name}(s={seed})')
        r.update({'config': base_config, 'save_name': config_name, 'seed': seed})

        if parsed_hs is not None:
            r['hidden_size'] = parsed_hs
        elif 'hidden_size' in df_test.columns:
            r['hidden_size'] = int(df_test['hidden_size'].iloc[0])
        elif base_config in _ALL_SEQ_CONFIGS and parsed_hs is None:
            r['hidden_size'] = HIDDEN_SIZE

        per_seed.append(r)

        if r['AUROC'] > best_auroc:
            best_auroc = r['AUROC']
            best_cal = (df_test['y_true'].values, df_test['y_prob'].values)

    hs = per_seed[0].get('hidden_size', None)
    agg = _aggregate_seeds(per_seed, base_config, hidden_size=hs)
    agg['save_name'] = config_name

    return agg, per_seed, best_cal


# Plots

_CONFIG_COLORS = {
    'D-seq':                         '#78909C',
    'Concat-seq':                    '#EF5350',
    'Late-Linear':                   '#00897B',
    'Late-Gated':                    '#E91E63',
    'XGBoost':                       '#B71C1C',
    'LightGBM':                      '#1B5E20',
    'RandomForest':                  '#E65100',
}

def _parse_config_name(config_name):
    """Split a config name into base name and hidden size, e.g. 'D-seq_h32' -> ('D-seq', 32)."""
    m = re.match(r'^(.+)_h(\d+)$', config_name)
    if m:
        return m.group(1), int(m.group(2))
    return config_name, None


def plot_comparison(all_agg, output_dir, title_suffix=''):
    """Plot the mean AUROC of each config with standard deviations across seeds."""
    names  = [r['name']  for r in all_agg]
    aurocs = [r['AUROC'] for r in all_agg]
    stds   = [r.get('AUROC_std', 0) for r in all_agg]
    colors = [_CONFIG_COLORS.get(r.get('config', r['name']), '#333')
              for r in all_agg]

    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.bar(names, aurocs, yerr=stds, capsize=5,
                  color=colors, alpha=0.9, width=0.6)

    for bar, auroc, std in zip(bars, aurocs, stds):
        ax.text(bar.get_x() + bar.get_width()/2, auroc + std + 0.002,
                f'{auroc:.4f}', ha='center', va='bottom', fontsize=9)

    ax.set_ylabel('AUROC')
    ax.set_ylim(0.74, min(0.86, max(aurocs) * 1.06))
    ax.set_title(f'All Architectures — AUROC Comparison{title_suffix}',
                 fontsize=12)
    plt.setp(ax.get_xticklabels(), rotation=25, ha='right')
    plt.tight_layout()
    path = os.path.join(output_dir, 'plot_comparison.png')
    plt.savefig(path, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  Saved: {path}")


def plot_scatter(all_agg, output_dir):
    """Plot sensitivity against specificity at the selected operating point."""
    fig, ax = plt.subplots(figsize=(9, 7))
    for r in all_agg:
        color = _CONFIG_COLORS.get(r.get('config', r['name']), '#333')
        ax.scatter(r[FOCUS_SPEC_COL], r[FOCUS_SENS_COL], s=140,
                   color=color, zorder=5, edgecolors='white', linewidth=0.5)
        ax.errorbar(r[FOCUS_SPEC_COL], r[FOCUS_SENS_COL],
                    xerr=r.get(f'{FOCUS_SPEC_COL}_std', 0),
                    yerr=r.get(f'{FOCUS_SENS_COL}_std', 0),
                    fmt='none', color=color, alpha=0.5, capsize=3)
        ax.annotate(r['name'],
                    (r[FOCUS_SPEC_COL], r[FOCUS_SENS_COL]),
                    textcoords='offset points', xytext=(8, 5), fontsize=9)

    ax.set_xlabel('Specificity (TNR)')
    ax.set_ylabel('Sensitivity (TPR)')
    ax.set_title(f'Sensitivity vs Specificity  [op={FOCUS_OP}]\n'
                 'Error bars = \u00b11 std across seeds', fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, 'plot_scatter.png')
    plt.savefig(path, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  Saved: {path}")


def plot_calibration_bars(all_agg, output_dir, phase_title='Models'):
    """Plot the Brier score and ECE of each config."""
    names = [r['name'] for r in all_agg]
    colors = [_CONFIG_COLORS.get(r.get('config', r['name']), '#333')
              for r in all_agg]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, (key, label) in zip(axes, [('Brier', 'Brier Score \u2193'),
                                        ('ECE', 'ECE \u2193')]):
        vals = [r.get(key, 0) for r in all_agg]
        stds = [r.get(f'{key}_std', 0) for r in all_agg]
        bars = ax.bar(names, vals, yerr=stds, capsize=5,
                      color=colors, alpha=0.9, width=0.6)
        for bar, v, s in zip(bars, vals, stds):
            ax.text(bar.get_x() + bar.get_width()/2, v + s + 0.001,
                    f'{v:.4f}', ha='center', va='bottom', fontsize=8)
        ax.set_ylabel(label)
        ax.set_title(f'{phase_title} \u2014 {label}')
        plt.setp(ax.get_xticklabels(), rotation=25, ha='right')

    plt.suptitle(f'{phase_title} \u2014 Calibration Metrics', fontsize=12, y=1.02)
    plt.tight_layout()
    path = os.path.join(output_dir, 'plot_calibration.png')
    plt.savefig(path, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  Saved: {path}")


def plot_reliability_diagram(calibration_data, output_dir, n_bins=10,
                              title='Reliability Diagram'):
    """Plot reliability diagrams; calibration_data maps a name to (y_true, y_prob)."""
    from sklearn.calibration import calibration_curve as sklearn_cal_curve

    n = len(calibration_data)
    if n == 0:
        return
    n_cols = min(n, 5)
    n_rows = (n + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows),
                             squeeze=False)

    for idx, (name, (y_true, y_prob)) in enumerate(calibration_data.items()):
        row, col = divmod(idx, n_cols)
        ax = axes[row][col]
        fraction_pos, mean_pred = sklearn_cal_curve(
            y_true, y_prob, n_bins=n_bins, strategy='uniform')

        ax.plot(mean_pred, fraction_pos, 's-', color='#1976D2',
                linewidth=2, markersize=6, label='Model')
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Perfect')

        ax2 = ax.twinx()
        ax2.hist(y_prob, bins=n_bins, range=(0, 1), alpha=0.15,
                 color='gray', edgecolor='none')
        ax2.set_ylabel('Count', fontsize=8, color='gray')
        ax2.tick_params(axis='y', labelsize=7, colors='gray')

        ax.set_xlabel('Mean predicted probability')
        ax.set_ylabel('Observed frequency')
        ax.set_title(name, fontsize=10)
        ax.set_aspect('equal')
        ax.legend(loc='upper left', fontsize=8)

    for idx in range(n, n_rows * n_cols):
        row, col = divmod(idx, n_cols)
        axes[row][col].axis('off')

    plt.suptitle(title, fontsize=12, y=1.02)
    plt.tight_layout()
    path = os.path.join(output_dir, 'plot_reliability_diagram.png')
    plt.savefig(path, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  Saved: {path}")


def plot_seq_comparison(seq_agg, output_dir):
    """Plot AUROC, sensitivity and specificity against hidden size for the recurrent models."""
    ablation_agg = [r for r in seq_agg if r.get('config') in _ALL_SEQ_CONFIGS]
    if not ablation_agg:
        return

    configs_present = sorted({r['config'] for r in ablation_agg})

    metrics = [('AUROC', 'AUROC'),
               (FOCUS_SENS_COL, 'Sensitivity (TPR)'),
               (FOCUS_SPEC_COL, 'Specificity (TNR)')]

    fig, axes = plt.subplots(1, len(metrics), figsize=(17, 6), sharex=False)
    for col, (key, label) in enumerate(metrics):
        ax = axes[col]
        for cfg in configs_present:
            rows = sorted([r for r in ablation_agg if r.get('config') == cfg],
                          key=lambda r: r.get('hidden_size', HIDDEN_SIZE))
            if not rows:
                continue
            hs    = [r.get('hidden_size', HIDDEN_SIZE)  for r in rows]
            means = [r[key]                              for r in rows]
            stds  = [r.get(f'{key}_std', 0)             for r in rows]
            color = _CONFIG_COLORS.get(cfg, '#333')
            ax.errorbar(hs, means, yerr=stds, marker='o', capsize=4,
                        label=cfg, color=color, linewidth=2)
        ax.set_xlabel('Hidden size'); ax.set_ylabel(label)
        ax.set_title(f'{label}')
        ax.set_xticks(HIDDEN_SIZES)
        ax.legend(fontsize=7, loc='best')
        if key == 'AUROC':
            ax.set_ylim(0.55, 0.90)

    plt.suptitle(f'All Sequence Models \u2014 Performance vs Hidden Size  [op={FOCUS_OP}]',
                 fontsize=12, y=1.01)
    plt.tight_layout()
    path = os.path.join(output_dir, 'plot_seq_comparison.png')
    plt.savefig(path, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  Saved: {path}")


def evaluate_all_configs(predictions_dir, output_dir):
    """Evaluate every config in predictions_dir and write result tables and plots."""
    configs = _discover_configs(predictions_dir)
    if not configs:
        print(f"No prediction files found in {predictions_dir}")
        return

    print(f"\n  Discovered {len(configs)} configs: {configs}\n")

    all_agg = []
    all_per_seed = []
    calibration_data = {}

    for config_name in configs:
        test_dfs, val_dfs = _load_config_files(predictions_dir, config_name)
        if test_dfs is None:
            continue

        print(f"\n{'─'*60}")
        print(f"  Config: {config_name}  ({len(test_dfs)} seeds)")
        print(f"{'─'*60}")

        agg, per_seed, best_cal = _evaluate_config(
            config_name, test_dfs, val_dfs)
        all_agg.append(agg)
        all_per_seed.extend(per_seed)
        if best_cal is not None:
            calibration_data[config_name] = best_cal

    os.makedirs(output_dir, exist_ok=True)

    pd.DataFrame(all_per_seed).to_csv(
        os.path.join(output_dir, 'results_per_seed.csv'), index=False)

    agg_df = pd.DataFrame(all_agg)
    agg_cols = [c for c in ['name', 'config', 'hidden_size',
                            'AUROC', 'AUROC_std',
                            'AUPRC', 'AUPRC_std',
                            'Sens_at_spec90', 'Sens_at_spec90_std',
                            'Spec_at_spec90', 'Spec_at_spec90_std',
                            'Sens_at_sens80', 'Sens_at_sens80_std',
                            'Spec_at_sens80', 'Spec_at_sens80_std',
                            'Brier', 'Brier_std',
                            'ECE', 'ECE_std',
                            'Thr_spec90', 'Thr_sens80']
                if c in agg_df.columns]
    agg_df[agg_cols].to_csv(
        os.path.join(output_dir, 'results_table.csv'), index=False)

    display_cols = [c for c in ['name', 'AUROC', 'AUROC_std',
                                'AUPRC', 'AUPRC_std',
                                'Sens_at_spec90', 'Sens_at_spec90_std',
                                'Spec_at_spec90', 'Spec_at_spec90_std',
                                'Sens_at_sens80', 'Sens_at_sens80_std',
                                'Spec_at_sens80', 'Spec_at_sens80_std',
                                'Brier', 'Brier_std',
                                'ECE', 'ECE_std']
                    if c in agg_df.columns]
    print(f"\n{'='*65}")
    print(f"  EVALUATION SUMMARY ({len(configs)} configs)")
    print(f"{'='*65}")
    print(agg_df[display_cols].to_string(index=False))

    if len(all_agg) < 2:
        return

    default_hs_agg = [r for r in all_agg
                      if r.get('hidden_size', HIDDEN_SIZE) == HIDDEN_SIZE]

    if default_hs_agg:
        plot_comparison(default_hs_agg, output_dir)
        plot_scatter(default_hs_agg, output_dir)
        plot_calibration_bars(default_hs_agg, output_dir)

    default_cal = {}
    for r in all_agg:
        if r.get('hidden_size', HIDDEN_SIZE) == HIDDEN_SIZE:
            sn = r.get('save_name', r.get('config'))
            if sn in calibration_data:
                default_cal[r['config']] = calibration_data[sn]
    if default_cal:
        plot_reliability_diagram(default_cal, output_dir,
                                  title='Reliability Diagrams')

    if len(HIDDEN_SIZES) > 1:
        plot_seq_comparison(all_agg, output_dir)


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate saved predictions from CSV files.')
    parser.add_argument('--predictions', type=str, default=None,
                        help='Path to a single TEST predictions CSV file.')
    parser.add_argument('--val_predictions', type=str, default=None,
                        help='Path to the corresponding VALIDATION predictions '
                             'CSV (used for threshold selection).')
    parser.add_argument('--predictions_dir', type=str, default=None,
                        help='Directory containing predictions CSVs. '
                             'Without --config: evaluates ALL configs found.')
    parser.add_argument('--config', type=str, default=None,
                        help='Config name to filter (e.g. Late-Gated or Late-Gated_h64). '
                             'A base name includes all hidden sizes.')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory for plots and result CSVs '
                             '(default: parent of predictions_dir).')
    args = parser.parse_args()

    # One file
    if args.predictions:
        print(f"Loading test: {args.predictions}")
        df_test = pd.read_csv(args.predictions)

        if args.val_predictions:
            val_path = args.val_predictions
        else:
            val_path = _infer_val_path(args.predictions)

        if val_path is None or not os.path.exists(val_path):
            print("ERROR: Validation predictions not found. "
                  "Provide --val_predictions or ensure "
                  "<config>_seed<N>_val.csv exists alongside the test file.")
            return

        print(f"Loading val:  {val_path}")
        df_val = pd.read_csv(val_path)
        evaluate_single(df_test, df_val)
        return

    # All configs in a directory
    if args.predictions_dir and not args.config:
        output_dir = args.output_dir or os.path.dirname(
            args.predictions_dir.rstrip('/'))
        evaluate_all_configs(args.predictions_dir, output_dir)
        return

    # One config in a directory; a base name includes all hidden sizes
    if args.predictions_dir and args.config:
        _, parsed_hs = _parse_config_name(args.config)
        if parsed_hs is not None:
            config_variants = [args.config]
        else:
            all_configs = _discover_configs(args.predictions_dir)
            config_variants = [c for c in all_configs
                               if _parse_config_name(c)[0] == args.config]
            if not config_variants:
                config_variants = [args.config]

        for config_variant in sorted(config_variants):
            test_dfs, val_dfs = _load_config_files(args.predictions_dir,
                                                    config_variant)
            if test_dfs is None:
                if len(config_variants) == 1:
                    pattern = os.path.join(args.predictions_dir,
                                           f'{config_variant}_seed*.csv')
                    print(f"No test files found matching: {pattern}")
                continue

            print(f"\n{'─'*60}")
            print(f"  Config: {config_variant}  ({len(test_dfs)} seeds)")
            print(f"{'─'*60}")

            if len(test_dfs) == 1:
                evaluate_single(test_dfs[0], val_dfs[0], name=config_variant)
            else:
                all_metrics = []
                for i, (df_test, df_val) in enumerate(zip(test_dfs, val_dfs)):
                    seed = (df_test['seed'].iloc[0]
                            if 'seed' in df_test.columns else i)
                    r = evaluate_single(
                        df_test, df_val,
                        name=f'{config_variant}_seed{seed}')
                    all_metrics.append(r)

                keys = ['AUROC', 'AUPRC', 'Sens_at_spec90', 'Spec_at_spec90',
                        'Sens_at_sens80', 'Spec_at_sens80', 'Brier', 'ECE']
                print(f"\nAggregated ({len(test_dfs)} seeds):")
                for k in keys:
                    vals = [r[k] for r in all_metrics]
                    mean = np.mean(vals)
                    std = (np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
                    print(f"  {k}: {mean:.4f} \u00b1 {std:.4f}")
        return

    parser.print_help()


if __name__ == '__main__':
    main()