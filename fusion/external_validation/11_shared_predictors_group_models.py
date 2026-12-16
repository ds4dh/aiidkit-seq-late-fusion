"""Step 11: pathogen-specific models on the shared predictors (42 + 8 pathogen-group predictors), trained on STCS only.
"""

import argparse
import sys
import time

import pandas as pd
from sklearn.metrics import average_precision_score

from ev_config import out_dir, FUSION_DIR, REPO_DIR
from brazil_io import patients
from crosswalk import crosswalk, check_complete as check_crosswalk
from ev_metrics import auc_ci, auc_diff_ci
from pathogens import MODELLED_GROUPS

# Use the fusion_pathogens modules (v3.8), not the fusion ones (v3.7), as in step 08
PATHO_DIR = REPO_DIR / 'fusion_pathogens'
sys.path[:] = [p for p in sys.path if p != str(FUSION_DIR)]
sys.path.insert(0, str(PATHO_DIR))
import fusion_config as PCFG                       # noqa: E402  (fusion_pathogens/fusion_config.py)
from data import load_sequences                    # noqa: E402
from models import LateGated                       # noqa: E402
from train import set_seed, train_model            # noqa: E402
from io_utils import save_model, load_model        # noqa: E402
from calibration import fit_calibrator             # noqa: E402
import ev_model_utils as U                         # noqa: E402

assert PCFG.DATASET_VERSION == 'v3.8', PCFG.DATASET_VERSION

OUT = out_dir('11_shared_predictors_group_models')
STEP08 = out_dir('08_all_predictors_group_models')
BRAZIL_CSV = out_dir('06_pathogen_dataset') / 'brazil_v38_cleaned.csv'
CONFIG, ARCH, HIDDEN = 'Late-Gated_h64', 'gru', 64
LABEL = 'label_infection_grp_{}_0030d'
SHARED = {'available', 'derived', 'partial'}
DEFAULT_GROUPS = ['enterobacterales', 'gram_positive', 'clostridium', 'gn_nonfermenters']
COHORTS = {'hcfmb_test': 'HCFMB test', 'stcs_test': 'STCS test'}
NEW, ALL_PRED, GEN = 'group model, shared (50)', 'group model, all predictors (108)', 'general model (100)'


# Data

def load_group(label):
    """STCS v3.8 splits and the HCFMB test set with the group label; blocks = (Xs, Xd, Y, pks, tss)."""
    pack = lambda d: (d[0], d[1], d[2], d[7], d[8])
    tr = load_sequences(PCFG.TRAIN_CSV, target_col=label)
    scaler, sf, dfeat, max_len = tr[4], tr[5], tr[6], tr[1].shape[1]
    data = {'stcs_train': pack(tr)}
    for name, path in [('stcs_val', PCFG.VAL_CSV), ('stcs_test', PCFG.TEST_CSV), ('hcfmb', str(BRAZIL_CSV))]:
        d = load_sequences(path, scaler=scaler, max_len=max_len, target_col=label)
        assert d[5] == sf and d[6] == dfeat
        data[name] = pack(d)
    data['hcfmb_test'] = U.select(data.pop('hcfmb'), patients('test'))
    return data, sf, dfeat


def shared_indices(sf, dfeat):
    cw = crosswalk('v3.8')
    s_idx = [i for i, f in enumerate(sf) if cw[f]['status'] in SHARED]
    d_idx = [j for j, f in enumerate(dfeat) if cw[f]['status'] in SHARED]
    return s_idx, d_idx


def inputs(block, s_idx, d_idx):
    return block[0][:, s_idx].contiguous(), block[1][:, :, d_idx].contiguous(), block[2]


# Training (as fusion_pathogens/exp_seq.run_config)

def train_group(group, data, s_idx, d_idx, seeds, device, eval_only):
    gdir = OUT / group
    tr, va = inputs(data['stcs_train'], s_idx, d_idx), inputs(data['stcs_val'], s_idx, d_idx)
    models = []
    for seed in seeds:
        ck = gdir / 'saved_models' / f'{CONFIG}_seed{seed}.pt'
        if ck.exists():
            m = LateGated(len(d_idx), len(s_idx), hidden_size=HIDDEN, arch=ARCH)
            load_model(m, str(ck))
            print(f'  [{group}] seed {seed}: loaded checkpoint')
        elif eval_only:
            raise SystemExit(f'--eval-only but no checkpoint {ck}')
        else:
            print(f'  [{group}] seed {seed}: training ...')
            t0 = time.time()
            set_seed(seed)
            m = LateGated(len(d_idx), len(s_idx), hidden_size=HIDDEN, arch=ARCH)
            m = train_model(m, *tr, *va, epochs=PCFG.EPOCHS, batch_size=PCFG.BATCH_SIZE, lr=PCFG.LR,
                            device=device, early_stopping_patience=PCFG.EARLY_STOPPING).cpu()
            save_model(m, CONFIG, seed, str(gdir),
                       extra_meta={'model_class': 'Late-Gated', 'arch': ARCH, 'hidden_size': HIDDEN,
                                   'n_dynamic': len(d_idx), 'n_static': len(s_idx), 'use_llr': False,
                                   'feature_set': 'shared50', 'target': LABEL.format(group)})
            print(f'    done in {(time.time() - t0) / 60:.1f} min')
        models.append(m.cpu().eval())
    return models


def predictions(group, models, data, s_idx, d_idx):
    """Ensemble predictions; Platt scaling from the STCS validation ensemble."""
    out = {}
    for c in ('stcs_val', 'stcs_test', 'hcfmb_test'):
        Xs, Xd, Y = inputs(data[c], s_idx, d_idx)
        out[c] = U.flatten(U.ensemble_probs(models, Xd, Xs), Y, data[c][3], data[c][4])
    cal = fit_calibrator(out['stcs_val'].p_raw.values, out['stcs_val'].y_true.values, method='platt')
    for c, d in out.items():
        d['p_cal'] = cal(d.p_raw.values)
        d.to_csv(OUT / group / f'predictions_{c}.csv', index=False)
    return out


# Evaluation

def references(group):
    """Group model with all predictors (p_cal) and general model (p_gen) from step 08, per cohort."""
    h = pd.read_csv(STEP08 / f'predictions_{group}_HCFMB_cohort.csv')
    s = pd.read_csv(STEP08 / f'predictions_{group}_STCS_test.csv')
    keep = ['patientkey', 'time_step', 'y_true', 'p_cal', 'p_gen']
    return {'hcfmb_test': h[h.patientkey.isin(patients('test'))][keep], 'stcs_test': s[keep]}


def evaluate(group, new, ref, n_boot):
    met, delta = [], []
    for c, name in COHORTS.items():
        d = new[c][['patientkey', 'time_step', 'y_true', 'p_cal']].rename(columns={'p_cal': 'p_new'}).merge(
            ref[c].rename(columns={'p_cal': 'p_all', 'p_gen': 'p_gen', 'y_true': 'y_ref'}),
            on=['patientkey', 'time_step'], validate='one_to_one')
        assert len(d) == len(new[c]) == len(ref[c]), f'{group} {name}: patient-months differ from step 08'
        assert (d.y_true == d.y_ref).all(), f'{group} {name}: labels differ from step 08'
        y, g = d.y_true.values, d.patientkey.values
        for model, col in [(GEN, 'p_gen'), (ALL_PRED, 'p_all'), (NEW, 'p_new')]:
            a, lo, hi = auc_ci(y, d[col].values, g, n_boot)
            met.append({'group': group, 'cohort': name, 'model': model, 'patients': d.patientkey.nunique(),
                        'positive_months': int(y.sum()), 'positive_patients': d.loc[d.y_true == 1, 'patientkey'].nunique(),
                        'event_rate': y.mean(), 'AUROC': a, 'AUROC_lo': lo, 'AUROC_hi': hi,
                        'AUPRC': average_precision_score(y, d[col])})
        for ref_name, col in [(ALL_PRED, 'p_all'), (GEN, 'p_gen')]:
            _, _, diff, lo, hi = auc_diff_ci(y, d.p_new.values, d[col].values, g, n_boot)
            delta.append({'group': group, 'cohort': name, 'model': NEW, 'reference': ref_name,
                          'delta': diff, 'lo': lo, 'hi': hi})
    return met, delta


def write_report(met, delta, feats, seeds, n_boot):
    tbl = pd.DataFrame([{
        'group': r.group, 'cohort': r.cohort, 'model': r.model,
        'positive months / patients': f'{r.positive_months} / {r.positive_patients}',
        'AUROC (95% CI)': f'{r.AUROC:.3f} ({r.AUROC_lo:.3f}-{r.AUROC_hi:.3f})',
        'AUPRC (event rate)': f'{r.AUPRC:.3f} ({r.event_rate:.3f})'} for _, r in met.iterrows()])
    dt = pd.DataFrame([{'group': r.group, 'cohort': r.cohort, 'reference': r.reference,
                        'Δ AUROC shared − reference (95% CI)': f'{r.delta:+.3f} ({r.lo:+.3f} to {r.hi:+.3f})'}
                       for _, r in delta.iterrows()])
    n_s = int((feats.pathway == 'baseline').sum()); n_d = int((feats.pathway == 'longitudinal').sum())
    with open(OUT / 'report.md', 'w') as fh:
        fh.write('# Step 11 — pathogen-group models on the shared predictors (trained on STCS only)\n\n'
                 f'Late-Gated GRU h{HIDDEN}, {len(seeds)}-seed ensembles, trained as the group models with all predictors '
                 f'(fusion_pathogens settings), inputs restricted to the {n_s + n_d} predictors HCFMB has '
                 f'({n_s} baseline + {n_d} longitudinal, incl. the 8 pathogen-group history inputs). Scored on '
                 'the group label (negatives include months with other bacteria, as in step 08). Group model with all predictors '
                 'model (108) and general model (100): step-08 predictions on the same months. 95% CIs: '
                 f'{n_boot} patient-clustered bootstrap resamples (paired for Δ).\n\n')
        fh.write(tbl.to_markdown(index=False) + '\n\n')
        fh.write('## Paired AUROC difference: shared-predictor group model − reference\n\n'
                 + dt.to_markdown(index=False) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--groups', nargs='+', default=DEFAULT_GROUPS, choices=list(MODELLED_GROUPS))
    ap.add_argument('--n-seeds', type=int, default=len(PCFG.SEEDS))
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--eval-only', action='store_true')
    args = ap.parse_args()
    seeds = list(PCFG.SEEDS)[:args.n_seeds]
    check_crosswalk('v3.8')

    met, delta, feats = [], [], None
    for group in args.groups:
        print(f'\n== {group}')
        data, sf, dfeat = load_group(LABEL.format(group))
        s_idx, d_idx = shared_indices(sf, dfeat)
        if feats is None:
            feats = pd.DataFrame([{'pathway': 'baseline', 'feature': sf[i]} for i in s_idx]
                                 + [{'pathway': 'longitudinal', 'feature': dfeat[j]} for j in d_idx])
            feats.to_csv(OUT / 'features.csv', index=False)
            print(f'  shared predictors: {len(s_idx)} baseline + {len(d_idx)} longitudinal')
        (OUT / group).mkdir(exist_ok=True)
        models = train_group(group, data, s_idx, d_idx, seeds, args.device, args.eval_only)
        new = predictions(group, models, data, s_idx, d_idx)
        m, d = evaluate(group, new, references(group), args.n_boot)
        met += m; delta += d
        for r in m:
            print(f"  {r['cohort']:10s} {r['model']:30s} AUROC {r['AUROC']:.3f} ({r['AUROC_lo']:.3f}-{r['AUROC_hi']:.3f})")

    met, delta = pd.DataFrame(met), pd.DataFrame(delta)
    met.to_csv(OUT / 'metrics.csv', index=False)
    delta.to_csv(OUT / 'delta_auroc.csv', index=False)
    write_report(met, delta, feats, seeds, args.n_boot)
    print('\n' + (OUT / 'report.md').read_text())


if __name__ == '__main__':
    main()