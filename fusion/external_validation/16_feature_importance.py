"""Step 16: integrated gradients of the shared-predictor models (appendix figure 3).

Usage: python 16_feature_importance.py [--plot-only]
"""

import argparse
from pathlib import Path
import importlib.util
import time

import numpy as np
import pandas as pd
import torch

from ev_config import out_dir, EV_DIR, FUSION_DIR

from fusion_config import SEEDS, STATIC_CAT, DYNAMIC_BINARY, TRAIN_CSV
from data import load_sequences
from models import LateGated
from io_utils import load_model


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


AC = _load('attribution_compute', FUSION_DIR / 'attribution_compute.py')
S09 = _load('s09', EV_DIR / '09_shared_predictors_model.py')

OUT = out_dir('16_feature_importance')
FSET = 'shared42'
MODELS = {  # name: (checkpoint folder, test set it is explained on)
    'STCS only (42)': (S09.OUT / FSET / 'STCS_only' / 'saved_models', 'stcs_test'),
    'HCFMB only (42)': (S09.OUT / FSET / 'HCFMB_only' / 'saved_models', 'hcfmb_test'),
    'fine-tuned, all weights (42)': (out_dir('10_shared_predictors_finetune') / 'all_weights' / 'saved_models', 'hcfmb_test'),
}
COLORS = ['#2a78d6', '#eb6834', '#1baf7a']          # categorical slots 1-3, fixed order
DISPLAY = {  # legend names of appendix figure 3
    'STCS only (42)': 'Trained on STCS, STCS',
    'HCFMB only (42)': 'Trained on HCFMB only, HCFMB',
    'fine-tuned, all weights (42)': 'Fine-tuned, HCFMB',
}


def label(name):
    """Display names of figure 6 (fusion/attribution_plot.py), if available."""
    try:
        return _load('attribution_plot', FUSION_DIR / 'attribution_plot.py').label(name)
    except Exception:
        return name


def load_seeds(folder, n_dyn, n_stat, seeds):
    models = []
    for s in seeds:
        m = LateGated(n_dyn, n_stat, hidden_size=S09.HIDDEN, arch=S09.ARCH)
        load_model(m, str(folder / f'{S09.CONFIG}_seed{s}.pt'))
        models.append(m.eval())
    return models


def explain(models, d, s_idx, d_idx, rs, report_sub, n_boot):
    """Mean |IG| per predictor (longitudinal, then reported baseline) with patient-clustered CI."""
    Xs, Xd, Y, pks, tss = d
    Xs, Xd = Xs[:, s_idx].contiguous(), Xd[:, :, d_idx].contiguous()
    Ynp = Y.numpy()
    valid = (Ynp == 0) | (Ynp == 1)
    blocks, wp, wt, c = [], [], [], 0
    for t in range(valid.shape[1]):                    # prediction months grouped by month index
        rows = np.where(valid[:, t])[0]
        if rows.size:
            blocks.append((t, rows, c, c + rows.size)); wp += rows.tolist(); wt += [t] * rows.size
            c += rows.size
    win_pk = np.array(pks, dtype=object)[np.array(wp), np.array(wt)].astype(str)
    _, inv = np.unique(win_pk, return_inverse=True)
    n_pat = inv.max() + 1
    Rd = torch.zeros_like(Xd)                           # reference 'zero' for longitudinal inputs
    acc, errs = None, []
    for k, m in enumerate(models):
        t0 = time.time()
        o, e = AC.ig_one_model(m, Xd, Xs, Rd, rs, report_sub, blocks)
        acc = o if acc is None else {key: acc[key] + o[key] for key in acc}
        errs.append(e)
        print(f'    seed {k + 1}/{len(models)}: {time.time() - t0:.0f} s (completeness error {100 * e:.2f}%)')
    A = np.hstack([acc['dyn'], acc['base']]) / len(models)
    W = AC.boot_weights(n_pat, n_boot, AC.SEED_BOOT)
    mean, lo, hi = AC.clustered_mean_ci(np.abs(A), inv, n_pat, W)
    return mean, lo, hi, n_pat, len(wp), float(np.mean(errs))


TOP_N = {'longitudinal': 15, 'baseline': 5}     # predictors shown in the figure (all are in importance.csv)
PLOT_COLORS = ['#0072B2', '#D55E00', '#009E73']  # STCS only, HCFMB only, fine-tuned
MM = 1.0 / 25.4


def plot(imp, path):
    """Appendix figure 3. Per pathway, the TOP_N predictors with the largest mean |IG| in the model trained
    on the STCS, ordered by that model (rank 1 on top); the other two models are shown for the same predictors.
    Three dots per predictor (one per model) with 95% CIs. Saves .png, .svg and .pdf."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'font.size': 6.5,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
        'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.labelsize': 6, 'ytick.labelsize': 6.5,
        'svg.fonttype': 'none', 'pdf.fonttype': 42})
    names = list(MODELS)
    pathways = ('longitudinal', 'baseline')
    shown = {}
    for pathway in pathways:
        d = imp[imp.pathway == pathway]
        stcs = d[d.model == names[0]].set_index('feature').mean_abs_ig
        shown[pathway] = stcs.nlargest(TOP_N[pathway]).sort_values().index.tolist()    # STCS top-N, STCS rank #1 on top
    fig, axes = plt.subplots(2, 1, figsize=(120 * MM, 135 * MM), sharex=True,
                             gridspec_kw={'height_ratios': [len(shown[p]) for p in pathways]})
    for ax, pathway in zip(axes, pathways):
        order = shown[pathway]
        d = imp[(imp.pathway == pathway) & imp.feature.isin(order)]
        y = {f: i for i, f in enumerate(order)}
        for i in range(0, len(order), 2):
            ax.axhspan(i - 0.5, i + 0.5, color='#f1efe8', lw=0, zorder=0)
        for k, (name, c) in enumerate(zip(names, PLOT_COLORS)):
            e = d[d.model == name]
            yy = e.feature.map(y) + (1 - k) * 0.25            # STCS model on top of each group
            ax.errorbar(e.mean_abs_ig, yy, xerr=[e.mean_abs_ig - e.ci_lo, e.ci_hi - e.mean_abs_ig],
                        fmt='o', ms=2.8, color=c, ecolor=c, elinewidth=0.8, capsize=0, label=name, zorder=3)
        ax.set_yticks(range(len(order)), [label(f) for f in order])
        ax.set_ylim(-0.5, len(order) - 0.5)
        ax.tick_params(axis='y', length=0)
        ax.set_title(f'{pathway.capitalize()} predictors', fontsize=7, fontweight='bold', loc='left')
        ax.grid(axis='x', color='#e6e5df', lw=0.5); ax.set_axisbelow(True)
    axes[-1].set_xlabel('Mean absolute integrated gradient (logit units)')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, [DISPLAY[n] for n in l], frameon=False, fontsize=6.5, loc='lower center', ncol=3,
               handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ('png', 'svg', 'pdf'):
        fig.savefig(Path(path).with_suffix('.' + ext), dpi=400, bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fast', action='store_true', help='32 IG steps, 1,000 bootstraps')
    ap.add_argument('--n-seeds', type=int, default=len(SEEDS))
    ap.add_argument('--plot-only', action='store_true',
                    help='redraw the figure from the saved importance.csv (no recomputation)')
    args = ap.parse_args()
    if args.plot_only:
        plot(pd.read_csv(OUT / 'importance.csv'), OUT / 'feature_importance.png')
        print(f"Figure redrawn from {OUT / 'importance.csv'}")
        return
    if args.fast:
        AC.P['n_steps'] = 32
    n_boot = 1000 if args.fast else AC.P['boot_reps']
    seeds = list(SEEDS)[:args.n_seeds]
    torch.set_grad_enabled(True)

    data, sf, dfeat = S09.load_all()
    s_idx, d_idx = S09.feature_indices(sf, dfeat, S09.FEATURE_SETS[FSET])
    n_cat = sum(f in STATIC_CAT for f in sf)
    # reported baseline predictors (non-nominal), indexed in the full and in the 42-predictor input
    full_report = [i for i in s_idx if sf[i] not in AC.NOMINAL and sf[i] not in AC.EXCLUDE_BASELINE]
    report_sub = [s_idx.index(i) for i in full_report]
    Xs_tr, _, _, _, scaler, sf_tr, _, _, _ = load_sequences(TRAIN_CSV)       # STCS training scalers
    assert sf_tr == sf
    rs_full, ref_table = AC.baseline_reference(sf, full_report, Xs_tr, scaler[1], n_cat)
    rs = rs_full[s_idx]
    ref_table.to_csv(OUT / 'baseline_reference.csv', index=False)
    feats = [dfeat[j] for j in d_idx] + [sf[i] for i in full_report]
    pathway = ['longitudinal'] * len(d_idx) + ['baseline'] * len(full_report)
    dyn_bin = {f for f in DYNAMIC_BINARY}
    print(f'{len(d_idx)} longitudinal + {len(full_report)} baseline predictors attributed '
          f'({len(s_idx) - len(full_report)} nominal baseline predictors stay at the patient value)')

    rows = []
    for name, (folder, cohort) in MODELS.items():
        print(f'\n== {name} on {S09.COHORTS[cohort]}')
        models = load_seeds(folder, len(d_idx), len(s_idx), seeds)
        mean, lo, hi, n_pat, n_win, err = explain(models, data[cohort], s_idx, d_idx, rs, report_sub, n_boot)
        print(f'   {n_pat} patients, {n_win} patient-months, IG completeness error {100 * err:.2f}%')
        order = np.argsort(-mean)
        rank = np.empty(len(mean), int); rank[order] = np.arange(1, len(mean) + 1)
        rows += [{'model': name, 'test_set': S09.COHORTS[cohort], 'pathway': p, 'feature': f,
                  'binary': f in dyn_bin, 'mean_abs_ig': m, 'ci_lo': a, 'ci_hi': b, 'rank': r}
                 for f, p, m, a, b, r in zip(feats, pathway, mean, lo, hi, rank)]

    imp = pd.DataFrame(rows)
    imp.to_csv(OUT / 'importance.csv', index=False)
    plot(imp, OUT / 'feature_importance.png')


if __name__ == '__main__':
    main()