"""Step 12: pathogen-specific models on the shared predictors, trained on HCFMB only.
"""

import argparse
import importlib.util
import time

import pandas as pd

from ev_config import out_dir, EV_DIR


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, EV_DIR / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S13 = _load('s13', '13_shared_predictors_group_finetune.py')    # data loading of step 13 (fit / inner val / test)
S11, PCFG, U = S13.S11, S13.PCFG, S13.U

OUT = out_dir('12_shared_predictors_group_models_hcfmb')
GROUPS = ['enterobacterales', 'gram_positive', 'clostridium', 'gn_nonfermenters']
PREDICT = ('hcfmb_val', 'hcfmb_test', 'stcs_test')


def train_group(group, data, s_idx, d_idx, seeds, device, eval_only):
    gdir = OUT / group
    (gdir / 'predictions').mkdir(parents=True, exist_ok=True)
    fit, val = S11.inputs(data['hcfmb_fit'], s_idx, d_idx), S11.inputs(data['hcfmb_val'], s_idx, d_idx)
    for seed in seeds:
        ck = gdir / 'saved_models' / f'{S11.CONFIG}_seed{seed}.pt'
        m = S11.LateGated(len(d_idx), len(s_idx), hidden_size=S11.HIDDEN, arch=S11.ARCH)
        if ck.exists():
            S11.load_model(m, str(ck))
            print(f'  [{group}] seed {seed}: loaded checkpoint')
        elif eval_only:
            raise SystemExit(f'--eval-only but no checkpoint {ck}')
        else:
            print(f'  [{group}] seed {seed}: training from scratch on {len(fit[0])} HCFMB patients ...')
            t0 = time.time()
            S11.set_seed(seed)
            m = S11.LateGated(len(d_idx), len(s_idx), hidden_size=S11.HIDDEN, arch=S11.ARCH)
            m = S11.train_model(m, *fit, *val, epochs=PCFG.EPOCHS, batch_size=PCFG.BATCH_SIZE, lr=PCFG.LR,
                                device=device, early_stopping_patience=PCFG.EARLY_STOPPING).cpu()
            S11.save_model(m, S11.CONFIG, seed, str(gdir),
                           extra_meta={'model_class': 'Late-Gated', 'arch': S11.ARCH, 'hidden_size': S11.HIDDEN,
                                       'n_dynamic': len(d_idx), 'n_static': len(s_idx), 'use_llr': False,
                                       'feature_set': 'shared50', 'target': S11.LABEL.format(group),
                                       'train': 'HCFMB fit (640)', 'early_stopping': 'HCFMB inner validation (160)'})
            print(f'    done in {(time.time() - t0) / 60:.1f} min')
        m = m.cpu().eval()
        for c in PREDICT:
            Xs, Xd, Y = S11.inputs(data[c], s_idx, d_idx)
            U.flatten(U.ensemble_probs([m], Xd, Xs), Y, data[c][3], data[c][4]) \
                .rename(columns={'p_raw': 'y_prob'}).assign(seed=seed) \
                .to_csv(gdir / 'predictions' / f'seed{seed}_{c}.csv', index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--groups', nargs='+', default=GROUPS, choices=GROUPS)
    ap.add_argument('--n-seeds', type=int, default=len(PCFG.SEEDS))
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--eval-only', action='store_true')
    args = ap.parse_args()
    seeds = list(PCFG.SEEDS)[:args.n_seeds]

    events = []
    for group in args.groups:
        print(f'\n== {group}')
        data, sf, dfeat = S13.load_group(S11.LABEL.format(group))
        s_idx, d_idx = S11.shared_indices(sf, dfeat)
        n = {c: int((data[c][2] == 1).sum()) for c in ('hcfmb_fit', 'hcfmb_val', 'hcfmb_test')}
        events.append({'group': group, 'fit': n['hcfmb_fit'], 'inner_val': n['hcfmb_val'], 'hcfmb_test': n['hcfmb_test']})
        print(f"  {len(s_idx)} baseline + {len(d_idx)} longitudinal predictors; group-positive months: "
              f"fit {n['hcfmb_fit']}, inner validation {n['hcfmb_val']}, test {n['hcfmb_test']}")
        train_group(group, data, s_idx, d_idx, seeds, args.device, args.eval_only)
    pd.DataFrame(events).to_csv(OUT / 'training_events.csv', index=False)
    print('\nDone. Results: python 17_results_tables.py')


if __name__ == '__main__':
    main()