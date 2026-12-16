"""Step 15: learning curves for Enterobacterales and Gram-positive bacteria, and figure 4 with the curves of step 14.

Usage: python 15_learning_curve_groups.py [--plot-only]
"""

import argparse
import importlib.util
import time

import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from ev_config import out_dir, EV_DIR
from brazil_io import patients


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, EV_DIR / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S13 = _load('s13', '13_shared_predictors_group_finetune.py')    # switches to the fusion_pathogens modules (v3.8)
S11, PCFG, U = S13.S11, S13.PCFG, S13.U

OUT = out_dir('15_learning_curve_groups')
STEP14, STEP13, STEP12 = out_dir('14_learning_curve'), out_dir('13_shared_predictors_group_finetune'), out_dir('12_shared_predictors_group_models_hcfmb')
GROUPS = ['enterobacterales', 'gram_positive']
SIZES = [25, 50, 100]                    # as in step 14
FULL = 800
VAL_FRAC = 0.20
FT, SCR = 'fine-tuned, all weights', 'HCFMB only'                  # names as in step 14
STRATEGIES = {FT: dict(start='group model', lr=1e-4), SCR: dict(start='random', lr=PCFG.LR)}
FOLDER = {FT: 'fine-tuned_all_weights', SCR: 'HCFMB_only'}
EVAL = {'hcfmb_test': 'HCFMB test', 'stcs_test': 'STCS test'}
ANY = 'any'
OUTCOMES = [ANY] + GROUPS
NAMES = {ANY: 'Any bacterial infection', 'enterobacterales': 'Enterobacterales', 'gram_positive': 'Gram-positive bacteria'}
OUTCOME_COLORS = {ANY: '#2a78d6', 'enterobacterales': '#1baf7a', 'gram_positive': '#eda100'}
STRATEGY_COLORS = {FT: '#2a78d6', SCR: '#eb6834'}                   # as in the step-14 figure


# Data and samples

def load_group(label):
    """STCS v3.8 test and HCFMB development / test with the group label (as step 13)."""
    pack = lambda d: (d[0], d[1], d[2], d[7], d[8])
    tr = S11.load_sequences(PCFG.TRAIN_CSV, target_col=label)
    scaler, sf, dfeat, max_len = tr[4], tr[5], tr[6], tr[1].shape[1]
    data = {}
    for name, path in [('stcs_test', PCFG.TEST_CSV), ('hcfmb', str(S11.BRAZIL_CSV))]:
        d = S11.load_sequences(path, scaler=scaler, max_len=max_len, target_col=label)
        assert d[5] == sf and d[6] == dfeat
        data[name] = pack(d)
    br = data.pop('hcfmb')
    data['hcfmb_dev'] = U.select(br, patients('development'))
    data['hcfmb_test'] = U.select(br, patients('test'))
    return data, sf, dfeat


def group_samples(dev, samples14):
    """Step-14 patients per (n, repeat); fit / early-stopping split redone stratified on the group outcome."""
    Y = dev[2].numpy()
    pos = dict(zip([p[0] for p in dev[3]], (Y == 1).any(1)))
    rows = []
    for (n, r), s in samples14.groupby(['n', 'repeat'], sort=True):
        keys = list(s.patientkey)                                   # step-14 order (nested, fixed)
        for v in (True, False):
            lst = [k for k in keys if pos[k] == v]
            n_val = max(1, int(round(VAL_FRAC * len(lst)))) if lst else 0
            rows += [{'repeat': r, 'n': n, 'patientkey': p, 'has_group_positive': v,
                      'part': 'early_stopping' if i >= len(lst) - n_val else 'fit'} for i, p in enumerate(lst)]
    out = pd.DataFrame(rows)
    ok = out.groupby(['n', 'repeat', 'part']).has_group_positive.any().unstack('part')
    bad = ok[~ok.all(axis=1)]
    assert bad.empty, f'samples without group events in a part: {bad.index.tolist()}'
    return out


# Training and prediction

def build(strategy, group, n_dyn, n_stat, seed):
    if STRATEGIES[strategy]['start'] == 'group model':
        return S13.start_model(group, n_dyn, n_stat, seed)           # step-11 checkpoint, same seed
    return S11.LateGated(n_dyn, n_stat, hidden_size=S11.HIDDEN, arch=S11.ARCH)


def run(strategy, group, n, r, sample, data, s_idx, d_idx, seeds, device, eval_only):
    rdir = OUT / FOLDER[strategy] / group / f'n{n}_r{r}'
    rdir.mkdir(parents=True, exist_ok=True)
    pred_file = rdir / 'predictions.csv'
    if pred_file.exists() and all((rdir / f'seed{s}.pt').exists() for s in seeds):
        return pd.read_csv(pred_file)
    part = {p: set(sample.patientkey[sample.part == p]) for p in ('fit', 'early_stopping')}
    tr = S11.inputs(U.select(data['hcfmb_dev'], part['fit']), s_idx, d_idx)
    va = S11.inputs(U.select(data['hcfmb_dev'], part['early_stopping']), s_idx, d_idx)
    P = {c: 0 for c in EVAL}
    for seed in seeds:
        ck = rdir / f'seed{seed}.pt'
        S11.set_seed(seed)
        m = build(strategy, group, len(d_idx), len(s_idx), seed)
        if ck.exists():
            m.load_state_dict(torch.load(ck, map_location='cpu'))
        elif eval_only:
            raise SystemExit(f'--eval-only but missing {ck}')
        else:
            t0 = time.time()
            m = S11.train_model(m, *tr, *va, epochs=PCFG.EPOCHS, batch_size=PCFG.BATCH_SIZE,
                                lr=STRATEGIES[strategy]['lr'], device=device,
                                early_stopping_patience=PCFG.EARLY_STOPPING).cpu()
            torch.save(m.state_dict(), ck)
            print(f'    [{strategy} | {group} | n={n} r={r}] seed {seed}: {time.time() - t0:.0f} s')
        m = m.cpu().eval()
        for c in EVAL:
            Xs, Xd, _ = S11.inputs(data[c], s_idx, d_idx)
            P[c] = P[c] + U.ensemble_probs([m], Xd, Xs) / len(seeds)
    out = pd.concat([U.flatten(P[c], data[c][2], data[c][3], data[c][4]).assign(cohort=c) for c in EVAL],
                    ignore_index=True)
    out.to_csv(pred_file, index=False)
    return out


def saved(strategy, group, n, seeds):
    """N = 0: step-11 ensemble (fine-tuning only); N = 800: step-13 (fine-tuned) or step-12 (HCFMB only)."""
    out = []
    for c in EVAL:
        if n == 0:
            d = pd.read_csv(S11.OUT / group / f'predictions_{c}.csv')[['patientkey', 'time_step', 'y_true', 'p_raw']]
        else:
            pdir = (STEP13 if strategy == FT else STEP12) / group / 'predictions'
            d = pd.concat([pd.read_csv(pdir / f'seed{s}_{c}.csv') for s in seeds])
            d = d.groupby(['patientkey', 'time_step'], as_index=False, sort=False).agg(
                y_true=('y_true', 'first'), p_raw=('y_prob', 'mean'))
        out.append(d.assign(cohort=c))
    return pd.concat(out, ignore_index=True)


def scores(strategy, outcome, n, r, pred):
    return [{'strategy': strategy, 'outcome': outcome, 'n': n, 'repeat': r, 'cohort': EVAL[c],
             'AUROC': roc_auc_score(pred[pred.cohort == c].y_true, pred[pred.cohort == c].p_raw)} for c in EVAL]


def any_bacterial():
    """Both curves of step 14 (any bacterial infection, 42 predictors)."""
    r = pd.read_csv(STEP14 / 'runs.csv')
    return r[['strategy', 'n', 'repeat', 'cohort', 'AUROC']].assign(outcome=ANY)


# Figures

# Figure 4 style
MM = 1.0 / 25.4
FS, FS_SMALL, FS_TITLE = 6.5, 5.5, 7
PAPER_COLORS = {FT: '#009E73', SCR: '#D55E00'}                        # fine-tuned green, from scratch orange
DASHED = (0, (3.5, 1.8))                                              # visible on both sides of a legend marker
LEGEND_NAMES = {  # legend text of figure 4
    ('fine-tuned', 'HCFMB test'): 'Fine-tuned, HCFMB',
    ('fine-tuned', 'STCS test'): 'Fine-tuned, STCS',
    ('scratch', 'HCFMB test'): 'Trained on HCFMB only, HCFMB',
}


def _panels(summ, panels, path, legend_order=None):
    """panels: list of (title, [(strategy, outcome, cohort, color, linestyle, label), ...]).
    Saves path (.png) and the same figure as .svg and .pdf."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': FS, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': FS_TITLE,
        'axes.labelsize': FS, 'xtick.labelsize': FS_SMALL + 0.5, 'ytick.labelsize': FS_SMALL + 0.5,
        'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
        'svg.fonttype': 'none', 'pdf.fonttype': 42})
    xs = [0] + SIZES + [FULL]
    pos = {n: i for i, n in enumerate(xs)}
    shown = pd.concat([summ[(summ.strategy == s) & (summ.outcome == o) & (summ.cohort == c)]
                       for _, lines in panels for s, o, c, *_ in lines])
    lo, hi, pad = shown.AUROC_min.min(), shown.AUROC_max.max(), 0.01
    fig, axes = plt.subplots(1, len(panels), figsize=(180 * MM, 62 * MM), sharey=True)
    handles = {}
    for ax, (letter, (title, lines)) in zip(axes, zip('ABC', panels)):
        for s, o, c, color, ls, label in lines:
            d = summ[(summ.strategy == s) & (summ.outcome == o) & (summ.cohort == c)].sort_values('n')
            if d.empty:
                continue
            x = d.n.map(pos)
            ax.fill_between(x, d.AUROC_min, d.AUROC_max, color=color, alpha=0.15, lw=0)
            h, = ax.plot(x, d.AUROC_mean, ls=ls, marker='o', color=color, lw=1.1, ms=2.8, label=label,
                         mfc='white' if ls == DASHED else color, mew=0.8)
            handles.setdefault(label, h)
        ax.set_xticks(range(len(xs)), [str(n) for n in xs])
        ax.set_xlabel('HCFMB patients used for training')
        ax.set_title(title, loc='left', fontsize=FS_TITLE, fontweight='bold')
        ax.text(-0.12, 1.06, letter, transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom')
        ax.set_ylim(lo - pad, hi + pad)
        ax.grid(axis='y', color='#e6e5df', lw=0.5); ax.set_axisbelow(True)
    axes[0].set_ylabel('AUROC')
    order = [k for k in (legend_order or list(handles)) if k in handles]
    fig.legend([handles[k] for k in order], order, frameon=False, fontsize=FS_SMALL + 0.5, loc='lower center',
               ncol=len(order), handlelength=3.0)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    for ext in ('png', 'svg', 'pdf'):
        fig.savefig(path.with_suffix('.' + ext), dpi=400, bbox_inches='tight')
    plt.close(fig)


def plot_by_outcome(summ, outcomes, path):
    names = {k: LEGEND_NAMES[('fine-tuned' if k[0] == FT else 'scratch', k[1])]
             for k in [(FT, 'HCFMB test'), (FT, 'STCS test'), (SCR, 'HCFMB test')]}
    lines = [(FT, 'HCFMB test', PAPER_COLORS[FT], '-', names[(FT, 'HCFMB test')]),
             (FT, 'STCS test', PAPER_COLORS[FT], DASHED, names[(FT, 'STCS test')]),
             (SCR, 'HCFMB test', PAPER_COLORS[SCR], '-', names[(SCR, 'HCFMB test')])]
    _panels(summ, [(NAMES[o], [(s, o, c, col, ls, lab) for s, c, col, ls, lab in lines]) for o in outcomes], path,
            legend_order=[l[-1] for l in lines])


def plot_by_strategy(summ, outcomes, path):
    panels = [('Fine-tuned, HCFMB test set', FT, 'HCFMB test'), ('HCFMB only, HCFMB test set', SCR, 'HCFMB test'),
              ('Fine-tuned, STCS test set', FT, 'STCS test')]
    _panels(summ, [(t, [(s, o, c, OUTCOME_COLORS[o], '-', NAMES[o]) for o in outcomes]) for t, s, c in panels], path)


# Main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--groups', nargs='+', default=GROUPS, choices=GROUPS)
    ap.add_argument('--strategies', nargs='+', default=list(STRATEGIES), choices=list(STRATEGIES))
    ap.add_argument('--n-seeds', type=int, default=len(PCFG.SEEDS))
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--eval-only', action='store_true')
    ap.add_argument('--plot-only', action='store_true', help='redraw the figures from summary.csv')
    args = ap.parse_args()
    if args.plot_only:
        summ = pd.read_csv(OUT / 'summary.csv')
        outcomes = [ANY] + args.groups
        plot_by_outcome(summ, outcomes, OUT / 'learning_curve_by_outcome.png')
        plot_by_strategy(summ, outcomes, OUT / 'learning_curve_by_strategy.png')
        print(f"Figures redrawn from {OUT / 'summary.csv'}")
        return
    seeds = list(PCFG.SEEDS)[:args.n_seeds]

    s14 = pd.read_csv(STEP14 / 'samples.csv')
    runs, samples = [], []
    for group in args.groups:
        print(f'\n== {group}')
        data, sf, dfeat = load_group(S11.LABEL.format(group))
        s_idx, d_idx = S11.shared_indices(sf, dfeat)
        smp = group_samples(data['hcfmb_dev'], s14)
        samples.append(smp.assign(group=group))
        for strat in args.strategies:
            for n in ((0, FULL) if strat == FT else (FULL,)):
                runs += scores(strat, group, n, 0, saved(strat, group, n, seeds))
            for n in SIZES:
                for r in sorted(smp.repeat.unique()):
                    s = smp[(smp.n == n) & (smp.repeat == r)]
                    pred = run(strat, group, n, r, s, data, s_idx, d_idx, seeds, args.device, args.eval_only)
                    runs += scores(strat, group, n, r, pred)
                    print(f"  {strat:24s} n={n} r={r} ({len(s)} patients, {int(s.has_group_positive.sum())} with "
                          f"group events): HCFMB test {runs[-2]['AUROC']:.3f}  STCS test {runs[-1]['AUROC']:.3f}")

    pd.concat(samples, ignore_index=True).to_csv(OUT / 'samples.csv', index=False)
    runs = pd.concat([any_bacterial(), pd.DataFrame(runs)], ignore_index=True)
    runs.to_csv(OUT / 'runs.csv', index=False)
    summ = runs.groupby(['strategy', 'outcome', 'n', 'cohort'], as_index=False).agg(
        repeats=('repeat', 'nunique'), AUROC_mean=('AUROC', 'mean'), AUROC_min=('AUROC', 'min'),
        AUROC_max=('AUROC', 'max'))
    summ.to_csv(OUT / 'summary.csv', index=False)
    outcomes = [ANY] + args.groups
    plot_by_outcome(summ, outcomes, OUT / 'learning_curve_by_outcome.png')
    plot_by_strategy(summ, outcomes, OUT / 'learning_curve_by_strategy.png')


if __name__ == '__main__':
    main()