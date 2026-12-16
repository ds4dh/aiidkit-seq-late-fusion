"""Step 13: the pathogen-specific models of step 11 fine-tuned on HCFMB (all weights, learning rate 1e-4).
"""

import argparse
import importlib.util
import time

import pandas as pd
from sklearn.metrics import average_precision_score

from ev_config import out_dir, EV_DIR
from brazil_io import patients, dev_inner_split
from ev_metrics import auc_ci, auc_diff_ci


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, EV_DIR / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S11 = _load('s11', '11_shared_predictors_group_models.py')   # switches to the fusion_pathogens modules (v3.8)
PCFG, U = S11.PCFG, S11.U

OUT = out_dir('13_shared_predictors_group_finetune')
STEP08, STEP10 = out_dir('08_all_predictors_group_models'), out_dir('10_shared_predictors_finetune')
LR_FT = 1e-4                                       # as step 10 'all weights'
GROUPS = ['enterobacterales', 'gram_positive', 'clostridium', 'gn_nonfermenters']
COHORTS = {'hcfmb_test': 'HCFMB test', 'stcs_test': 'STCS test'}
KEYS = ['patientkey', 'time_step']
MIN_POS = 30
GEN, GRP = 'general model (100)', 'group model, shared (50)'
FT_BAC, FT_GRP = 'fine-tuned on all bacteria (42)', 'group model fine-tuned on the group (50)'
MODELS = [GEN, GRP, FT_BAC, FT_GRP]


# Data (as step 11, plus the HCFMB development split of steps 09 and 10)

def load_group(label):
    """STCS v3.8 test and HCFMB fit / inner validation / test with the group label."""
    pack = lambda d: (d[0], d[1], d[2], d[7], d[8])
    tr = S11.load_sequences(PCFG.TRAIN_CSV, target_col=label)
    scaler, sf, dfeat, max_len = tr[4], tr[5], tr[6], tr[1].shape[1]
    data = {}
    for name, path in [('stcs_test', PCFG.TEST_CSV), ('hcfmb', str(S11.BRAZIL_CSV))]:
        d = S11.load_sequences(path, scaler=scaler, max_len=max_len, target_col=label)
        assert d[5] == sf and d[6] == dfeat
        data[name] = pack(d)
    inner = dev_inner_split()
    br = data.pop('hcfmb')
    data['hcfmb_fit'] = U.select(br, set(inner.patientkey[inner.inner == 'fit']))
    data['hcfmb_val'] = U.select(br, set(inner.patientkey[inner.inner == 'inner_val']))
    data['hcfmb_test'] = U.select(br, patients('test'))
    assert not set(inner.patientkey) & patients('test')
    return data, sf, dfeat


# Fine-tuning

def start_model(group, n_dyn, n_stat, seed):
    ck = S11.OUT / group / 'saved_models' / f'{S11.CONFIG}_seed{seed}.pt'
    if not ck.exists():
        raise SystemExit(f'Missing step-11 checkpoint {ck}: run 11_shared_predictors_group_models.py for {group} first.')
    m = S11.LateGated(n_dyn, n_stat, hidden_size=S11.HIDDEN, arch=S11.ARCH)
    S11.load_model(m, str(ck))
    m.train()
    return m


def finetune(group, data, s_idx, d_idx, seeds, device, eval_only):
    gdir = OUT / group
    (gdir / 'predictions').mkdir(parents=True, exist_ok=True)
    fit, val = S11.inputs(data['hcfmb_fit'], s_idx, d_idx), S11.inputs(data['hcfmb_val'], s_idx, d_idx)
    for seed in seeds:
        ck = gdir / 'saved_models' / f'{S11.CONFIG}_seed{seed}.pt'
        if ck.exists():
            m = S11.LateGated(len(d_idx), len(s_idx), hidden_size=S11.HIDDEN, arch=S11.ARCH)
            S11.load_model(m, str(ck))
            print(f'  [{group}] seed {seed}: loaded checkpoint')
        elif eval_only:
            raise SystemExit(f'--eval-only but no checkpoint {ck}')
        else:
            S11.set_seed(seed)
            m = start_model(group, len(d_idx), len(s_idx), seed)
            print(f'  [{group}] seed {seed}: fine-tuning the group model on the group label, lr {LR_FT:g} ...')
            t0 = time.time()
            m = S11.train_model(m, *fit, *val, epochs=PCFG.EPOCHS, batch_size=PCFG.BATCH_SIZE, lr=LR_FT,
                                device=device, early_stopping_patience=PCFG.EARLY_STOPPING).cpu()
            S11.save_model(m, S11.CONFIG, seed, str(gdir),
                           extra_meta={'model_class': 'Late-Gated', 'arch': S11.ARCH, 'hidden_size': S11.HIDDEN,
                                       'n_dynamic': len(d_idx), 'n_static': len(s_idx), 'use_llr': False,
                                       'feature_set': 'shared50', 'target': S11.LABEL.format(group),
                                       'start': 'step 11 group model', 'finetune': f'all weights, lr {LR_FT:g}'})
            print(f'    done in {(time.time() - t0) / 60:.1f} min')
        m = m.cpu().eval()
        for c in ('hcfmb_val', *COHORTS):                     # inner validation: Platt scaling in step 17
            Xs, Xd, Y = S11.inputs(data[c], s_idx, d_idx)
            U.flatten(U.ensemble_probs([m], Xd, Xs), Y, data[c][3], data[c][4]) \
                .rename(columns={'p_raw': 'y_prob'}).assign(seed=seed) \
                .to_csv(gdir / 'predictions' / f'seed{seed}_{c}.csv', index=False)


# Final comparison on the group label

def ensemble(pdir, cohort, seeds, with_y=False):
    files = [pdir / f'seed{s}_{cohort}.csv' for s in seeds]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise SystemExit(f'Missing predictions {missing[0]} (and {len(missing) - 1} more): run that step first.')
    df = pd.concat([pd.read_csv(f) for f in files])
    agg = {'p': ('y_prob', 'mean')} | ({'y_true': ('y_true', 'first')} if with_y else {})
    return df.groupby(KEYS, as_index=False, sort=False).agg(**agg)


def frames(group, seeds):
    """Per cohort: the labelled patient-months of the group label with the predictions of every model."""
    test = patients('test')
    g08 = {'hcfmb_test': pd.read_csv(STEP08 / f'predictions_{group}_HCFMB_cohort.csv'),
           'stcs_test': pd.read_csv(STEP08 / f'predictions_{group}_STCS_test.csv')}
    out = {}
    for c in COHORTS:
        d = ensemble(OUT / group / 'predictions', c, seeds, with_y=True).rename(columns={'p': FT_GRP})
        n = len(d)
        s11 = pd.read_csv(S11.OUT / group / f'predictions_{c}.csv')
        assert len(s11) == n and set(map(tuple, s11[KEYS].values)) == set(map(tuple, d[KEYS].values)), \
            f'{group} {COHORTS[c]}: patient-months differ from step 11'
        d = d.merge(s11[KEYS + ['y_true', 'p_raw']].rename(columns={'y_true': 'y12', 'p_raw': GRP}), on=KEYS)
        assert (d.y_true == d.y12).all(), f'{group} {COHORTS[c]}: labels differ from step 11'
        r08 = g08[c][g08[c].patientkey.isin(test)] if c == 'hcfmb_test' else g08[c]
        d = d.merge(r08[KEYS + ['p_gen']].rename(columns={'p_gen': GEN}), on=KEYS)
        d = d.merge(ensemble(STEP10 / 'all_weights' / 'predictions', c, seeds).rename(columns={'p': FT_BAC}), on=KEYS)
        assert len(d) == n, f'{group} {COHORTS[c]}: {n - len(d)} labelled patient-months missing in a model'
        out[c] = d.drop(columns='y12').reset_index(drop=True)
    return out


def evaluate(group, fr, n_boot):
    met, delta = [], []
    for c, d in fr.items():
        y, g = d.y_true.values.astype(int), d.patientkey.values
        for model in MODELS:
            a, lo, hi = auc_ci(y, d[model].values, g, n_boot)
            met.append({'group': group, 'cohort': COHORTS[c], 'model': model, 'positive_months': int(y.sum()),
                        'positive_patients': d.loc[d.y_true == 1, 'patientkey'].nunique(), 'event_rate': y.mean(),
                        'AUROC': a, 'AUROC_lo': lo, 'AUROC_hi': hi, 'AUPRC': average_precision_score(y, d[model])})
        for ref in (GRP, FT_BAC):
            _, _, diff, lo, hi = auc_diff_ci(y, d[FT_GRP].values, d[ref].values, g, n_boot)
            delta.append({'group': group, 'cohort': COHORTS[c], 'reference': ref, 'delta': diff, 'lo': lo, 'hi': hi})
    return met, delta


def write_report(met, delta, events, seeds, n_boot):
    expl = set(events.group[events.exploratory])
    tag = lambda g: f'{g} (exploratory)' if g in expl else g
    ev = pd.DataFrame([{'group': tag(r.group), 'fit (640 patients)': r.fit, 'inner validation (160)': r.inner_val,
                        'HCFMB test (344)': r.hcfmb_test} for _, r in events.iterrows()])
    tbl = pd.DataFrame([{
        'group': tag(r.group), 'cohort': r.cohort, 'model': r.model,
        'positive months / patients': f'{r.positive_months} / {r.positive_patients}',
        'AUROC (95% CI)': f'{r.AUROC:.3f} ({r.AUROC_lo:.3f}-{r.AUROC_hi:.3f})',
        'AUPRC (event rate)': f'{r.AUPRC:.3f} ({r.event_rate:.3f})'} for _, r in met.iterrows()])
    dt = pd.DataFrame([{'group': tag(r.group), 'cohort': r.cohort, 'reference': r.reference,
                        'Δ AUROC group model fine-tuned on the group − reference (95% CI)':
                            f'{r.delta:+.3f} ({r.lo:+.3f} to {r.hi:+.3f})'} for _, r in delta.iterrows()])
    with open(OUT / 'report.md', 'w') as fh:
        fh.write('# Step 13 — group model fine-tuned on its group label vs general model fine-tuned on all bacteria\n\n'
                 f'{len(seeds)}-seed ensembles, all models scored on the group label (negatives include months with '
                 'other bacteria; months censored for the group outcome left out), same patient-months for every '
                 'model. Transported: general model (100, step 08) and group model on the shared predictors '
                 '(50, step 11), both trained on STCS only. Fine-tuned on HCFMB (all weights, lr 1e-4, 640 fit '
                 'patients, early stopping on 160): general model on all bacteria (42, step 10) and group model '
                 'on the group (50, this step). 95% CIs: '
                 f'{n_boot} patient-clustered bootstrap resamples (paired for Δ). Exploratory: fewer than {MIN_POS} '
                 'positive months in the inner validation set (early stopping) or in the HCFMB test set.\n\n')
        fh.write('## HCFMB positive months of the group label\n\n' + ev.to_markdown(index=False) + '\n\n')
        fh.write('## Discrimination on the group label\n\n' + tbl.to_markdown(index=False) + '\n\n')
        fh.write('## Paired AUROC difference: group model fine-tuned on the group − reference\n\n'
                 + dt.to_markdown(index=False) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--groups', nargs='+', default=GROUPS, choices=GROUPS)
    ap.add_argument('--n-seeds', type=int, default=len(PCFG.SEEDS))
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--eval-only', action='store_true')
    args = ap.parse_args()
    seeds = list(PCFG.SEEDS)[:args.n_seeds]

    met, delta, events = [], [], []
    for group in args.groups:
        print(f'\n== {group}')
        data, sf, dfeat = load_group(S11.LABEL.format(group))
        s_idx, d_idx = S11.shared_indices(sf, dfeat)
        n = {c: int((data[c][2] == 1).sum()) for c in ('hcfmb_fit', 'hcfmb_val', 'hcfmb_test')}
        events.append({'group': group, 'fit': n['hcfmb_fit'], 'inner_val': n['hcfmb_val'], 'hcfmb_test': n['hcfmb_test'],
                       'exploratory': min(n['hcfmb_val'], n['hcfmb_test']) < MIN_POS})
        print(f"  {len(s_idx)} baseline + {len(d_idx)} longitudinal predictors; group-positive months: "
              f"fit {n['hcfmb_fit']}, inner validation {n['hcfmb_val']}, test {n['hcfmb_test']}")
        finetune(group, data, s_idx, d_idx, seeds, args.device, args.eval_only)
        m, d = evaluate(group, frames(group, seeds), args.n_boot)
        met += m; delta += d
        for r in m:
            print(f"  {r['cohort']:10s} {r['model']:42s} AUROC {r['AUROC']:.3f} ({r['AUROC_lo']:.3f}-{r['AUROC_hi']:.3f})")

    met, delta, events = pd.DataFrame(met), pd.DataFrame(delta), pd.DataFrame(events)
    met.to_csv(OUT / 'metrics.csv', index=False)
    delta.to_csv(OUT / 'delta_auroc.csv', index=False)
    events.to_csv(OUT / 'finetune_events.csv', index=False)
    write_report(met, delta, events, seeds, args.n_boot)
    print('\n' + (OUT / 'report.md').read_text())


if __name__ == '__main__':
    main()