"""Step 09: Late-Gated trained on the 42 predictors recorded in both cohorts, on STCS only and on HCFMB only.
"""

import argparse
import time

import numpy as np
import pandas as pd
import torch

from ev_config import out_dir, PRED_07, MIN_SENS
from crosswalk import CROSSWALK
from brazil_io import patients, dev_inner_split
from ev_metrics import auc_ci, auc_diff_ci

from fusion_config import TRAIN_CSV, VAL_CSV, TEST_CSV, SEEDS
from data import load_sequences
from models import LateGated
from train import set_seed, train_model
from io_utils import save_model, load_model
from calibration import fit_calibrator
from metrics import find_threshold_at_sensitivity

OUT = out_dir('09_shared_predictors_model')
BRAZIL_CSV = out_dir('04_cleaned') / 'brazil_cleaned.csv'
STEP07 = out_dir('07_all_predictors_model')
ARCH, HIDDEN, CONFIG = 'gru', 64, 'Late-Gated_h64'
BATCH = 256

FEATURE_SETS = {'shared42': {'available', 'derived', 'partial'}}
VARIANTS = {  # training data, early-stopping data, data for Platt scaling + threshold
    'STCS only': dict(train=['stcs_train'], val=['stcs_val'], calib='stcs_val'),
    'HCFMB only': dict(train=['hcfmb_fit'], val=['hcfmb_val'], calib='hcfmb_val'),
}
PREDICT_ON = ['stcs_val', 'stcs_test', 'hcfmb_dev', 'hcfmb_test']   # hcfmb_val is part of hcfmb_dev
COHORTS = {'hcfmb_test': 'HCFMB test', 'stcs_test': 'STCS test'}  # evaluated, primary first
GENERAL = 'general model (100)'


def slug(name):
    return name.replace(' ', '_')


# Data: every block is (Xs, Xd, Y, patientkeys, time_steps), first axis = patient

def select(d, keys):
    Xs, Xd, Y, pks, tss = d
    idx = [i for i, p in enumerate(pks) if p[0] in keys]
    assert len(idx) == len(keys), f'{len(keys) - len(idx)} selected patients not found in the data'
    return Xs[idx], Xd[idx], Y[idx], [pks[i] for i in idx], [tss[i] for i in idx]


def load_all():
    print('Loading STCS (scalers fitted on STCS train) and HCFMB ...')
    tr = load_sequences(TRAIN_CSV)
    scaler, sf, dfeat, max_len = tr[4], tr[5], tr[6], tr[1].shape[1]
    pack = lambda d: (d[0], d[1], d[2], d[7], d[8])
    data = {'stcs_train': pack(tr)}
    for name, path in [('stcs_val', VAL_CSV), ('stcs_test', TEST_CSV), ('hcfmb', str(BRAZIL_CSV))]:
        d = load_sequences(path, scaler=scaler, max_len=max_len)
        assert d[5] == sf and d[6] == dfeat
        data[name] = pack(d)
    inner = dev_inner_split()
    inner.to_csv(OUT / 'dev_inner_split.csv', index=False)
    br = data.pop('hcfmb')
    data['hcfmb_fit'] = select(br, set(inner.patientkey[inner.inner == 'fit']))
    data['hcfmb_val'] = select(br, set(inner.patientkey[inner.inner == 'inner_val']))
    data['hcfmb_dev'] = select(br, patients('development'))
    data['hcfmb_test'] = select(br, patients('test'))
    assert not set(inner.patientkey) & patients('test')
    for k, d in data.items():
        print(f'  {k:11s} {len(d[0]):6d} patients  {int((d[2] == 1).sum()):6d} positive months')
    return data, sf, dfeat


def feature_indices(sf, dfeat, statuses):
    s = [i for i, f in enumerate(sf) if CROSSWALK[f]['status'] in statuses]
    d = [j for j, f in enumerate(dfeat) if CROSSWALK[f]['status'] in statuses]
    return s, d


def inputs(data, names, s_idx, d_idx):
    """Concatenate blocks (same padded length) and keep the feature subset."""
    Xs = torch.cat([data[n][0][:, s_idx] for n in names]).contiguous()
    Xd = torch.cat([data[n][1][:, :, d_idx] for n in names]).contiguous()
    Y = torch.cat([data[n][2] for n in names])
    return Xs, Xd, Y


@torch.no_grad()
def predict(model, Xs, Xd):
    model.eval()
    return np.concatenate([torch.sigmoid(model(Xd[i:i + BATCH], Xs[i:i + BATCH])).numpy()
                           for i in range(0, Xd.shape[0], BATCH)])


def flatten(P, d):
    Y = d[2].numpy()
    valid = (Y == 0) | (Y == 1)
    return pd.DataFrame({'patientkey': np.asarray(d[3], dtype=object)[valid],
                         'time_step': np.asarray(d[4])[valid].astype(int),
                         'y_true': Y[valid].astype(int), 'y_prob': P[valid]})


# Training

def train_variant(fset, variant, data, s_idx, d_idx, seeds, device, eval_only):
    vdir = OUT / fset / slug(variant)
    (vdir / 'predictions').mkdir(parents=True, exist_ok=True)
    spec = VARIANTS[variant]
    tr = va = None
    for seed in seeds:
        ck = vdir / 'saved_models' / f'{CONFIG}_seed{seed}.pt'
        model = LateGated(len(d_idx), len(s_idx), hidden_size=HIDDEN, arch=ARCH)
        if ck.exists():
            load_model(model, str(ck))
            print(f'  [{fset} | {variant}] seed {seed}: loaded checkpoint')
        elif eval_only:
            raise SystemExit(f'--eval-only but no checkpoint {ck}')
        else:
            if tr is None:
                tr = inputs(data, spec['train'], s_idx, d_idx)
                va = inputs(data, spec['val'], s_idx, d_idx)
            print(f'  [{fset} | {variant}] seed {seed}: training on {len(tr[0])} patients, '
                  f'early stopping on {len(va[0])} ...')
            t0 = time.time()
            set_seed(seed)
            model = LateGated(len(d_idx), len(s_idx), hidden_size=HIDDEN, arch=ARCH)
            model = train_model(model, *tr, *va, device=device).cpu()
            save_model(model, CONFIG, seed, str(vdir),
                       extra_meta={'model_class': 'Late-Gated', 'arch': ARCH, 'hidden_size': HIDDEN,
                                   'n_dynamic': len(d_idx), 'n_static': len(s_idx), 'use_llr': False,
                                   'feature_set': fset, 'variant': variant,
                                   'train': spec['train'], 'early_stopping': spec['val']})
            print(f'    done in {(time.time() - t0) / 60:.1f} min')
        model = model.cpu().eval()
        for split in PREDICT_ON:
            Xs, Xd, _ = inputs(data, [split], s_idx, d_idx)
            flatten(predict(model, Xs, Xd), data[split]).assign(seed=seed) \
                .to_csv(vdir / 'predictions' / f'seed{seed}_{split}.csv', index=False)


def ensemble(fset, variant, split, seeds):
    vdir = OUT / fset / slug(variant) / 'predictions'
    df = pd.concat([pd.read_csv(vdir / f'seed{s}_{split}.csv') for s in seeds])
    return df.groupby(['patientkey', 'time_step'], as_index=False, sort=False).agg(
        y_true=('y_true', 'first'), p_raw=('y_prob', 'mean'))


def calibrated_predictions(fset, variant, seeds, inner):
    """Ensemble per cohort + Platt scaling and threshold from the variant's calibration data."""
    ens = {s: ensemble(fset, variant, s, seeds) for s in PREDICT_ON}
    val_keys = set(inner.patientkey[inner.inner == 'inner_val'])
    ens['hcfmb_val'] = ens['hcfmb_dev'][ens['hcfmb_dev'].patientkey.isin(val_keys)]
    c = ens[VARIANTS[variant]['calib']]
    cal = fit_calibrator(c.p_raw.values, c.y_true.values, method='platt')
    thr = find_threshold_at_sensitivity(c.y_true.values, cal(c.p_raw.values), MIN_SENS)
    fit_keys = set(inner.patientkey[inner.inner == 'fit'])
    out = []
    for split in PREDICT_ON:
        d = ens[split].assign(p_cal=lambda x: cal(x.p_raw.values), cohort=split)
        if split == 'hcfmb_dev':
            d['dev_part'] = np.where(d.patientkey.isin(fit_keys), 'fit', 'inner_val')
        out.append(d)
    return pd.concat(out, ignore_index=True), thr


# General model (reference): the model with all predictors, step-07 predictions

def general_model():
    test = patients('test')
    hc = pd.read_csv(STEP07 / PRED_07['hcfmb_primary'])
    assert set(hc.patientkey) <= test
    st = pd.read_csv(STEP07 / PRED_07['stcs_all'])
    return {'hcfmb_test': hc, 'stcs_test': st}


# Evaluation

def metric_row(fset, model, cohort, df, n_boot):
    from sklearn.metrics import average_precision_score
    auc, lo, hi = auc_ci(df.y_true.values, df.p_cal.values, df.patientkey.values, n_boot=n_boot)
    return {'feature_set': fset, 'model': model, 'cohort': COHORTS[cohort], 'patients': df.patientkey.nunique(),
            'patient_months': len(df), 'events': int(df.y_true.sum()),
            'positive_patients': df.loc[df.y_true == 1, 'patientkey'].nunique(), 'event_rate': df.y_true.mean(),
            'AUROC': auc, 'AUROC_lo': lo, 'AUROC_hi': hi, 'AUPRC': average_precision_score(df.y_true, df.p_cal)}


def paired_delta(fset, model, ref_name, cohort, df, ref, n_boot):
    d = df.merge(ref[['patientkey', 'time_step', 'p_cal']].rename(columns={'p_cal': 'p_ref'}),
                 on=['patientkey', 'time_step'], validate='one_to_one')
    assert len(d) == len(df) == len(ref), 'patient-months differ between the two models'
    a, b, diff, lo, hi = auc_diff_ci(d.y_true.values, d.p_cal.values, d.p_ref.values,
                                     d.patientkey.values, n_boot=n_boot)
    return {'feature_set': fset, 'model': model, 'reference': ref_name, 'cohort': COHORTS[cohort],
            'AUROC_model': a, 'AUROC_reference': b, 'delta': diff, 'lo': lo, 'hi': hi}


def write_report(met, delta, n_boot, seeds):
    tbl = pd.DataFrame([{
        'model': r.model, 'cohort': r.cohort, 'positive months / patients': f'{r.events} / {r.positive_patients}',
        'AUROC (95% CI)': f'{r.AUROC:.3f} ({r.AUROC_lo:.3f}-{r.AUROC_hi:.3f})',
        'AUPRC (event rate)': f'{r.AUPRC:.3f} ({r.event_rate:.3f})'} for _, r in met.iterrows()])
    dt = pd.DataFrame([{'model': r.model, 'cohort': r.cohort,
                        'Δ AUROC vs general model (95% CI)': f'{r.delta:+.3f} ({r.lo:+.3f} to {r.hi:+.3f})'}
                       for _, r in delta.iterrows()])
    with open(OUT / 'report.md', 'w') as fh:
        fh.write('# Step 09 — Late-Gated retrained on the 42 shared predictors\n\n'
                 f'GRU h{HIDDEN}, {len(seeds)}-seed ensembles. STCS only: trained, stopped and Platt-scaled on '
                 'STCS (no HCFMB data). HCFMB only: trained on 640 HCFMB development patients, stopped and '
                 'Platt-scaled on the other 160. General model = the model with all 100 predictors, step-07 '
                 f'predictions. The HCFMB test set is used only here. 95% CIs: {n_boot} patient-clustered '
                 'bootstrap resamples (paired for Δ).\n\n')
        fh.write(tbl.to_markdown(index=False) + '\n\n')
        fh.write('## Paired AUROC difference vs the general model\n\n' + dt.to_markdown(index=False) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', nargs='+', default=['shared42'], choices=list(FEATURE_SETS))
    ap.add_argument('--variants', nargs='+', default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument('--n-seeds', type=int, default=len(SEEDS))
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--eval-only', action='store_true')
    args = ap.parse_args()
    seeds = list(SEEDS)[:args.n_seeds]

    data, sf, dfeat = load_all()
    inner = pd.read_csv(OUT / 'dev_inner_split.csv')
    gen = general_model()
    met, delta, feats = [], [], []
    for cohort in COHORTS:
        met.append(metric_row('-', GENERAL, cohort, gen[cohort], args.n_boot))

    for fset in args.sets:
        s_idx, d_idx = feature_indices(sf, dfeat, FEATURE_SETS[fset])
        n = len(s_idx) + len(d_idx)
        print(f'\n== {fset}: {len(s_idx)} baseline + {len(d_idx)} longitudinal predictors')
        feats += [{'feature_set': fset, 'pathway': 'baseline', 'feature': sf[i],
                   'status': CROSSWALK[sf[i]]['status']} for i in s_idx]
        feats += [{'feature_set': fset, 'pathway': 'longitudinal', 'feature': dfeat[j],
                   'status': CROSSWALK[dfeat[j]]['status']} for j in d_idx]
        for variant in args.variants:
            train_variant(fset, variant, data, s_idx, d_idx, seeds, args.device, args.eval_only)
            p, _ = calibrated_predictions(fset, variant, seeds, inner)
            p.to_csv(OUT / f'predictions_{fset}_{slug(variant)}.csv', index=False)
            name = f'{variant} ({n})'
            for cohort in COHORTS:
                df = p[p.cohort == cohort].reset_index(drop=True)
                r = metric_row(fset, name, cohort, df, args.n_boot)
                met.append(r)
                delta.append(paired_delta(fset, name, GENERAL, cohort, df, gen[cohort], args.n_boot))
                print(f"  {variant:10s} {COHORTS[cohort]:10s} AUROC {r['AUROC']:.3f} "
                      f"({r['AUROC_lo']:.3f}-{r['AUROC_hi']:.3f})  AUPRC {r['AUPRC']:.3f}  "
                      f"Δ vs general {delta[-1]['delta']:+.3f}")

    met, delta = pd.DataFrame(met), pd.DataFrame(delta)
    met.to_csv(OUT / 'metrics.csv', index=False)
    delta.to_csv(OUT / 'delta_auroc.csv', index=False)
    pd.DataFrame(feats).to_csv(OUT / 'features.csv', index=False)
    write_report(met, delta, args.n_boot, seeds)
    print('\n' + (OUT / 'report.md').read_text())


if __name__ == '__main__':
    main()