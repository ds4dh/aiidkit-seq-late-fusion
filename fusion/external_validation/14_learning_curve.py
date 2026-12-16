"""Step 14: HCFMB test AUROC by number of HCFMB patients, fine-tuned vs trained on HCFMB only (any bacterial infection).
"""

import argparse
import importlib.util
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

from ev_config import out_dir, EV_DIR

from fusion_config import SEEDS, LR
from models import LateGated
from train import set_seed, train_model


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, EV_DIR / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S10 = _load('s10', '10_shared_predictors_finetune.py')
S09 = S10.S09

OUT = out_dir('14_learning_curve')
FSET = 'shared42'
SIZES = [25, 50, 100]
FULL = 800
REPEATS = 2
N_SEEDS = 10                                 # 10-seed ensembles, as in steps 09 and 10
VAL_FRAC = 0.20
SAMPLE_SEED = 20261124
FT, SCR = 'fine-tuned, all weights', 'HCFMB only'
STRATEGIES = {FT: dict(start='stcs', lr=1e-4), SCR: dict(start='random', lr=LR)}
FOLDER = {FT: 'fine-tuned_all_weights', SCR: 'HCFMB_only'}
FULL_DIRS = {FT: S10.OUT / 'all_weights' / 'predictions',          # N = 800 (steps 09 / 10)
             SCR: S09.OUT / FSET / 'HCFMB_only' / 'predictions'}
ZERO_DIR = S09.OUT / FSET / 'STCS_only' / 'predictions'              # N = 0 (fine-tuning only)
EVAL = ['hcfmb_test', 'stcs_test']


# Samples

def draw_samples(dev):
    """Nested stratified samples per repeat, each split into fit / early-stopping patients."""
    Y = dev[2].numpy()
    keys = [p[0] for p in dev[3]]
    pos = dict(zip(keys, (Y == 1).any(1)))
    rows = []
    for r in range(REPEATS):
        rng = np.random.default_rng(SAMPLE_SEED + r)
        strata = {v: rng.permutation([k for k in sorted(keys) if pos[k] == v]) for v in (True, False)}
        share = {v: len(strata[v]) / len(keys) for v in strata}
        for n in SIZES:
            for v, lst in strata.items():
                k = max(1, int(round(n * share[v])))
                take = list(lst[:k])                              # nested: first k of a fixed order
                n_val = max(1, int(round(VAL_FRAC * k)))          # early stopping: the last n_val of the k
                rows += [{'repeat': r, 'n': n, 'patientkey': p, 'has_positive_month': bool(v),
                          'part': 'early_stopping' if i >= k - n_val else 'fit'} for i, p in enumerate(take)]
    s = pd.DataFrame(rows)
    assert s.groupby(['repeat', 'n', 'part']).has_positive_month.any().all(), 'a part without positive months'
    return s


# Training and prediction

def build(strategy, n_dyn, n_stat, seed):
    if STRATEGIES[strategy]['start'] == 'stcs':
        return S10.build('all weights', n_dyn, n_stat, seed)      # STCS-only checkpoint, all weights trainable
    return LateGated(n_dyn, n_stat, hidden_size=S09.HIDDEN, arch=S09.ARCH)


def run(strategy, n, r, sample, data, s_idx, d_idx, seeds, device, eval_only):
    """Ensemble predictions on the two test sets for one (strategy, size, repeat)."""
    rdir = OUT / FOLDER[strategy] / f'n{n}_r{r}'
    rdir.mkdir(parents=True, exist_ok=True)
    pred_file = rdir / 'predictions.csv'
    if pred_file.exists() and all((rdir / f'seed{s}.pt').exists() for s in seeds):
        return pd.read_csv(pred_file)
    part = {p: set(sample.patientkey[sample.part == p]) for p in ('fit', 'early_stopping')}
    data['_fit'] = S09.select(data['hcfmb_dev'], part['fit'])
    data['_es'] = S09.select(data['hcfmb_dev'], part['early_stopping'])
    tr = S09.inputs(data, ['_fit'], s_idx, d_idx)
    va = S09.inputs(data, ['_es'], s_idx, d_idx)
    P = {c: 0 for c in EVAL}
    for seed in seeds:
        ck = rdir / f'seed{seed}.pt'
        set_seed(seed)
        model = build(strategy, len(d_idx), len(s_idx), seed)
        if ck.exists():
            model.load_state_dict(torch.load(ck, map_location='cpu'))
        elif eval_only:
            raise SystemExit(f'--eval-only but missing {ck}')
        else:
            t0 = time.time()
            model = train_model(model, *tr, *va, lr=STRATEGIES[strategy]['lr'], device=device).cpu()
            torch.save(model.state_dict(), ck)
            print(f'    [{strategy} | n={n} r={r}] seed {seed}: {time.time() - t0:.0f} s')
        model = model.cpu().eval()
        for c in EVAL:
            Xs, Xd, _ = S09.inputs(data, [c], s_idx, d_idx)
            P[c] = P[c] + S09.predict(model, Xs, Xd) / len(seeds)
    out = pd.concat([S09.flatten(P[c], data[c]).assign(cohort=c) for c in EVAL], ignore_index=True)
    out.to_csv(pred_file, index=False)
    return out


def saved_ensemble(pdir, seeds):
    """Ensemble of saved per-seed predictions of steps 09 / 10 (N = 0 and N = 800)."""
    out = []
    for c in EVAL:
        df = pd.concat([pd.read_csv(pdir / f'seed{s}_{c}.csv') for s in seeds])
        out.append(df.groupby(['patientkey', 'time_step'], as_index=False, sort=False)
                   .agg(y_true=('y_true', 'first'), y_prob=('y_prob', 'mean')).assign(cohort=c))
    return pd.concat(out, ignore_index=True)


# Evaluation

def scores(strategy, n, r, n_patients, pred):
    rows = []
    for c in EVAL:
        d = pred[pred.cohort == c]
        rows.append({'strategy': strategy, 'n': n, 'repeat': r, 'local_patients': n_patients,
                     'cohort': S09.COHORTS[c], 'AUROC': roc_auc_score(d.y_true, d.y_prob),
                     'AUPRC': average_precision_score(d.y_true, d.y_prob)})
    return rows


def general_model():
    g = S09.general_model()
    return {S09.COHORTS[c]: roc_auc_score(g[c].y_true, g[c].p_cal) for c in EVAL}


def plot(summ, ref, path):
    """One panel: AUROC vs HCFMB patients. Solid = HCFMB test (the external validation), dashed =
    STCS test of the fine-tuned model (does it keep what it learned in STCS?)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    xs = [0] + SIZES + [FULL]
    pos = {n: i for i, n in enumerate(xs)}
    blue, orange = '#2a78d6', '#eb6834'                        # categorical slots 1-2, fixed order
    lines = [(FT, 'HCFMB test', blue, '-', 'fine-tuned, all weights: HCFMB test'),
             (SCR, 'HCFMB test', orange, '-', 'HCFMB only: HCFMB test'),
             (FT, 'STCS test', blue, '--', 'fine-tuned, all weights: STCS test')]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    # reference labels: under the HCFMB line; above the STCS line (the fine-tuned STCS curve runs just below it)
    for cohort, dy, va in (('HCFMB test', -3, 'top'), ('STCS test', 3, 'bottom')):
        ax.axhline(ref[cohort], ls=':', lw=1, color='#9a9992')
        ax.annotate(f'general model, {cohort} {ref[cohort]:.3f}', (len(xs) - 0.8, ref[cohort]), xytext=(0, dy),
                    textcoords='offset points', fontsize=8, color='#5f5e5a', ha='right', va=va,
                    annotation_clip=False)
    for strat, cohort, c, ls, label in lines:
        d = summ[(summ.strategy == strat) & (summ.cohort == cohort)].sort_values('n')
        x = d.n.map(pos)
        ax.fill_between(x, d.AUROC_min, d.AUROC_max, color=c, alpha=0.15, lw=0)
        ax.plot(x, d.AUROC_mean, ls=ls, marker='o', color=c, lw=2, ms=5, label=label)
    ax.set_xticks(range(len(xs)), [str(n) for n in xs])
    ax.set_xlabel('HCFMB patients used for updating')
    ax.set_ylabel('AUROC')
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.grid(axis='y', color='#e6e5df', lw=0.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc='lower right')
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sizes', nargs='+', type=int, default=SIZES)
    ap.add_argument('--repeats', type=int, default=REPEATS)
    ap.add_argument('--n-seeds', type=int, default=N_SEEDS)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--eval-only', action='store_true')
    args = ap.parse_args()
    seeds = list(SEEDS)[:args.n_seeds]

    data, sf, dfeat = S09.load_all()
    s_idx, d_idx = S09.feature_indices(sf, dfeat, S09.FEATURE_SETS[FSET])
    samples = draw_samples(data['hcfmb_dev'])
    samples.to_csv(OUT / 'samples.csv', index=False)

    runs = scores(FT, 0, 0, 0, saved_ensemble(ZERO_DIR, seeds))
    for strat, pdir in FULL_DIRS.items():
        runs += scores(strat, FULL, 0, FULL, saved_ensemble(pdir, seeds))
    for n in args.sizes:
        for r in range(args.repeats):
            smp = samples[(samples.n == n) & (samples.repeat == r)]
            print(f'\n== n={n} (actual {len(smp)}), repeat {r}')
            for strat in STRATEGIES:
                pred = run(strat, n, r, smp, data, s_idx, d_idx, seeds, args.device, args.eval_only)
                runs += scores(strat, n, r, len(smp), pred)
                print(f"  {strat:24s} HCFMB test AUROC {runs[-2]['AUROC']:.3f}  STCS test {runs[-1]['AUROC']:.3f}")

    runs = pd.DataFrame(runs)
    runs.to_csv(OUT / 'runs.csv', index=False)
    summ = runs.groupby(['strategy', 'n', 'cohort'], as_index=False).agg(
        local_patients=('local_patients', 'mean'), repeats=('repeat', 'nunique'),
        AUROC_mean=('AUROC', 'mean'), AUROC_min=('AUROC', 'min'), AUROC_max=('AUROC', 'max'),
        AUPRC_mean=('AUPRC', 'mean'))
    summ.to_csv(OUT / 'summary.csv', index=False)
    ref = general_model()
    plot(summ, ref, OUT / 'learning_curve.png')


if __name__ == '__main__':
    main()