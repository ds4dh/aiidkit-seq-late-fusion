"""Step 10: the STCS model of step 09 fine-tuned on HCFMB (all weights, learning rate 1e-4).
"""

import argparse
import importlib.util
import time

import numpy as np
import pandas as pd
import torch

from ev_config import out_dir, EV_DIR, MIN_SENS

from fusion_config import SEEDS
from models import LateGated
from train import set_seed, train_model
from io_utils import save_model, load_model
from calibration import fit_calibrator
from metrics import find_threshold_at_sensitivity


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, EV_DIR / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S09 = _load('s09', '09_shared_predictors_model.py')          # same data loading, prediction and metrics as step 09

OUT = out_dir('10_shared_predictors_finetune')
FSET = 'shared42'
START = S09.OUT / FSET / 'STCS_only' / 'saved_models'
STEP09_MODELS = ['STCS only', 'HCFMB only']
STRATEGIES = {'all weights': 1e-4}  # name: learning rate


def build(strategy, n_dyn, n_stat, seed):
    m = LateGated(n_dyn, n_stat, hidden_size=S09.HIDDEN, arch=S09.ARCH)
    ck = START / f'{S09.CONFIG}_seed{seed}.pt'
    if not ck.exists():
        raise SystemExit(f'Missing step-09 checkpoint {ck}: run 09_shared_predictors_model.py first.')
    load_model(m, str(ck))
    m.train()
    return m


def finetune(strategy, data, s_idx, d_idx, seeds, device, eval_only):
    sdir = OUT / S09.slug(strategy)
    (sdir / 'predictions').mkdir(parents=True, exist_ok=True)
    lr = STRATEGIES[strategy]
    tr = va = None
    for seed in seeds:
        ck = sdir / 'saved_models' / f'{S09.CONFIG}_seed{seed}.pt'
        if ck.exists():
            model = LateGated(len(d_idx), len(s_idx), hidden_size=S09.HIDDEN, arch=S09.ARCH)
            load_model(model, str(ck))
            print(f'  [{strategy}] seed {seed}: loaded checkpoint')
        elif eval_only:
            raise SystemExit(f'--eval-only but no checkpoint {ck}')
        else:
            if tr is None:
                tr = S09.inputs(data, ['hcfmb_fit'], s_idx, d_idx)
                va = S09.inputs(data, ['hcfmb_val'], s_idx, d_idx)
            set_seed(seed)
            model = build(strategy, len(d_idx), len(s_idx), seed)
            n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f'  [{strategy}] seed {seed}: fine-tuning {n_train} weights, lr {lr:g} ...')
            t0 = time.time()
            model = train_model(model, *tr, *va, lr=lr, device=device).cpu()
            save_model(model, S09.CONFIG, seed, str(sdir),
                       extra_meta={'model_class': 'Late-Gated', 'arch': S09.ARCH, 'hidden_size': S09.HIDDEN,
                                   'n_dynamic': len(d_idx), 'n_static': len(s_idx), 'use_llr': False,
                                   'feature_set': FSET, 'fine_tune': strategy, 'lr': lr,
                                   'start': str(START / f'{S09.CONFIG}_seed{seed}.pt')})
            print(f'    done in {(time.time() - t0) / 60:.1f} min')
        model = model.cpu().eval()
        for split in S09.PREDICT_ON:
            Xs, Xd, _ = S09.inputs(data, [split], s_idx, d_idx)
            S09.flatten(S09.predict(model, Xs, Xd), data[split]).assign(seed=seed) \
                .to_csv(sdir / 'predictions' / f'seed{seed}_{split}.csv', index=False)


def calibrated_predictions(strategy, seeds, inner):
    sdir = OUT / S09.slug(strategy) / 'predictions'
    ens = {}
    for split in S09.PREDICT_ON:
        df = pd.concat([pd.read_csv(sdir / f'seed{s}_{split}.csv') for s in seeds])
        ens[split] = df.groupby(['patientkey', 'time_step'], as_index=False, sort=False).agg(
            y_true=('y_true', 'first'), p_raw=('y_prob', 'mean'))
    val_keys = set(inner.patientkey[inner.inner == 'inner_val'])
    c = ens['hcfmb_dev'][ens['hcfmb_dev'].patientkey.isin(val_keys)]
    cal = fit_calibrator(c.p_raw.values, c.y_true.values, method='platt')
    thr = find_threshold_at_sensitivity(c.y_true.values, cal(c.p_raw.values), MIN_SENS)
    fit_keys = set(inner.patientkey[inner.inner == 'fit'])
    out = []
    for split in S09.PREDICT_ON:
        d = ens[split].assign(p_cal=lambda x: cal(x.p_raw.values), cohort=split)
        if split == 'hcfmb_dev':
            d['dev_part'] = np.where(d.patientkey.isin(fit_keys), 'fit', 'inner_val')
        out.append(d)
    return pd.concat(out, ignore_index=True), thr


def step09_model(variant, n):
    """Test-set predictions of a step-09 model."""
    p = pd.read_csv(S09.OUT / f'predictions_{FSET}_{S09.slug(variant)}.csv')
    return {c: p[p.cohort == c].reset_index(drop=True) for c in S09.COHORTS}, f'{variant} ({n})'


def write_report(met, delta, n_boot, seeds):
    tbl = pd.DataFrame([{
        'model': r.model, 'cohort': r.cohort, 'positive months / patients': f'{r.events} / {r.positive_patients}',
        'AUROC (95% CI)': f'{r.AUROC:.3f} ({r.AUROC_lo:.3f}-{r.AUROC_hi:.3f})',
        'AUPRC (event rate)': f'{r.AUPRC:.3f} ({r.event_rate:.3f})'} for _, r in met.iterrows()])
    dt = pd.DataFrame([{'model': r.model, 'reference': r.reference, 'cohort': r.cohort,
                        'Δ AUROC (95% CI)': f'{r.delta:+.3f} ({r.lo:+.3f} to {r.hi:+.3f})'}
                       for _, r in delta.iterrows()])
    with open(OUT / 'report.md', 'w') as fh:
        fh.write('# Step 10 — STCS model fine-tuned on HCFMB development patients\n\n'
                 f'42 shared predictors, {len(seeds)}-seed ensembles. Fine-tuning starts from the step-09 '
                 '"STCS only" models; weights fitted on 640 HCFMB development patients, early stopping and Platt '
                 'scaling on the other 160. General model = the model with all 100 predictors. Step-09 rows '
                 f'repeated for comparison. 95% CIs: {n_boot} patient-clustered bootstrap resamples (paired for Δ). '
                 '\n')
        fh.write(tbl.to_markdown(index=False) + '\n\n')
        fh.write('## Paired AUROC difference (fine-tuned − reference)\n\n' + dt.to_markdown(index=False) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--strategies', nargs='+', default=list(STRATEGIES), choices=list(STRATEGIES))
    ap.add_argument('--n-seeds', type=int, default=len(SEEDS))
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--eval-only', action='store_true')
    args = ap.parse_args()
    seeds = list(SEEDS)[:args.n_seeds]

    data, sf, dfeat = S09.load_all()
    inner = pd.read_csv(S09.OUT / 'dev_inner_split.csv')
    s_idx, d_idx = S09.feature_indices(sf, dfeat, S09.FEATURE_SETS[FSET])
    n = len(s_idx) + len(d_idx)
    print(f'\n{FSET}: {len(s_idx)} baseline + {len(d_idx)} longitudinal predictors')

    gen = S09.general_model()
    met, delta = [], []
    for cohort in S09.COHORTS:
        met.append(S09.metric_row('-', S09.GENERAL, cohort, gen[cohort], args.n_boot))
    step09 = {}
    for v in STEP09_MODELS:
        p, name = step09_model(v, n)
        step09[v] = (p, name)
        for cohort in S09.COHORTS:
            met.append(S09.metric_row(FSET, name, cohort, p[cohort], args.n_boot))
    refs = {S09.GENERAL: gen, step09['HCFMB only'][1]: step09['HCFMB only'][0]}

    for strategy in args.strategies:
        print(f'\n== fine-tune {strategy}')
        finetune(strategy, data, s_idx, d_idx, seeds, args.device, args.eval_only)
        p, _ = calibrated_predictions(strategy, seeds, inner)
        p.to_csv(OUT / f'predictions_{S09.slug(strategy)}.csv', index=False)
        name = f'fine-tuned, {strategy} ({n})'
        for cohort in S09.COHORTS:
            df = p[p.cohort == cohort].reset_index(drop=True)
            r = S09.metric_row(FSET, name, cohort, df, args.n_boot)
            met.append(r)
            for ref_name, ref in refs.items():
                if ref_name == S09.GENERAL or cohort == 'hcfmb_test':   # vs HCFMB only: HCFMB test only
                    delta.append(S09.paired_delta(FSET, name, ref_name, cohort, df, ref[cohort], args.n_boot))
            print(f"  {S09.COHORTS[cohort]:10s} AUROC {r['AUROC']:.3f} ({r['AUROC_lo']:.3f}-{r['AUROC_hi']:.3f})  "
                  f"AUPRC {r['AUPRC']:.3f}")

    met, delta = pd.DataFrame(met), pd.DataFrame(delta)
    met.to_csv(OUT / 'metrics.csv', index=False)
    delta.to_csv(OUT / 'delta_auroc.csv', index=False)
    write_report(met, delta, args.n_boot, seeds)
    print('\n' + (OUT / 'report.md').read_text())


if __name__ == '__main__':
    main()