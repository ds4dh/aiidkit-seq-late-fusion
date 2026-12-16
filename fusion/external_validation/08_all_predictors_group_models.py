"""Step 08: the pathogen-specific models with all predictors applied without retraining to HCFMB, as in step 07.
"""

import argparse
import glob
import sys

import pandas as pd
from sklearn.metrics import average_precision_score

from ev_config import out_dir, FUSION_DIR, REPO_DIR, PRED_07
from brazil_io import patients
from crosswalk import crosswalk, check_complete as check_crosswalk
from ev_metrics import auc_ci, auc_diff_ci
from pathogens import MODELLED_GROUPS

# Use the fusion_pathogens modules (v3.8), not the fusion ones (v3.7)
PATHO_DIR = REPO_DIR / 'fusion_pathogens'
sys.path[:] = [p for p in sys.path if p != str(FUSION_DIR)]
sys.path.insert(0, str(PATHO_DIR))
import fusion_config as PCFG                       # noqa: E402  (fusion_pathogens/fusion_config.py)
from data import load_sequences                    # noqa: E402
from models import LateGated                       # noqa: E402
from io_utils import load_model, load_meta         # noqa: E402
from calibration import fit_calibrator             # noqa: E402
import ev_model_utils as U                         # noqa: E402

assert PCFG.DATASET_VERSION == 'v3.8', PCFG.DATASET_VERSION

OUT = out_dir('08_all_predictors_group_models')
BRAZIL_CSV = out_dir('06_pathogen_dataset') / 'brazil_v38_cleaned.csv'
MODEL_ROOT = PATHO_DIR / 'outputs_pathogens' / 'seq_gru'
CONFIG_NAME, HIDDEN = 'Late-Gated', 64
CENTER = 'Procedure provider'
MIN_POS = 30                                       # fewer positive months: shown, but flagged
LABEL = 'label_infection_grp_{}_0030d'


def load_models(group, n_dyn, n_stat):
    models = []
    for s in PCFG.SEEDS:
        base = MODEL_ROOT / group / 'saved_models' / f'{CONFIG_NAME}_h{HIDDEN}_seed{s}'
        meta = load_meta(str(base) + '.json')
        assert meta['n_dynamic'] == n_dyn and meta['n_static'] == n_stat and not meta.get('use_llr'), meta
        m = LateGated(n_dyn, n_stat, hidden_size=meta['hidden_size'], arch=meta['arch'])
        models.append(load_model(m, str(base) + '.pt').eval())
    return models


def saved_ensemble(group, split):
    pat = f'{CONFIG_NAME}_h{HIDDEN}_seed*' + ('_val.csv' if split == 'val' else '.csv')
    files = [f for f in glob.glob(str(MODEL_ROOT / group / 'predictions' / pat))
             if split == 'val' or not f.endswith('_val.csv')]
    assert len(files) == len(PCFG.SEEDS), (group, split, len(files))
    df = pd.concat([pd.read_csv(f) for f in files])
    return df.groupby(['patientkey', 'time_step'], as_index=False).agg(y_true=('y_true', 'first'),
                                                                       y_prob=('y_prob', 'mean'))


def evaluate(name, group, d, n_boot):
    y = d.y_true.values
    r = {'group': group, 'cohort': name, 'patients': d.patientkey.nunique(), 'patient_months': len(d),
         'positive_months': int(y.sum()), 'positive_patients': d.loc[d.y_true == 1, 'patientkey'].nunique(),
         'low_events': bool(y.sum() < MIN_POS)}
    if r['positive_patients'] < 2:
        return r
    a, b, diff, lo, hi = auc_diff_ci(y, d.p_cal.values, d.p_gen.values, d.patientkey.values, n_boot)
    _, alo, ahi = auc_ci(y, d.p_cal.values, d.patientkey.values, n_boot)
    r.update({'AUROC': a, 'AUROC_lo': alo, 'AUROC_hi': ahi, 'AUPRC': average_precision_score(y, d.p_cal),
              'general_AUROC': b, 'general_AUPRC': average_precision_score(y, d.p_gen),
              'delta_AUROC': diff, 'delta_lo': lo, 'delta_hi': hi, 'event_rate': y.mean()})
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fast', action='store_true')
    n_boot = 100 if ap.parse_args().fast else 1000
    check_crosswalk('v3.8')
    cw = crosswalk('v3.8')

    print('Loading STCS v3.8 train (scalers) ...')
    _, Xd_tr, _, _, scaler, sf, dfeat, _, _ = load_sequences(PCFG.TRAIN_CSV)
    max_len = Xd_tr.shape[1]
    del Xd_tr
    center_idx = sf.index(CENTER)
    n_abs = sum(cw[f]['status'] == 'absent' for f in sf + dfeat)
    print(f'  absent in HCFMB: {n_abs} predictors, handled by the STCS cleaning rules (step 06); center averaged')

    test, dev = patients('test'), patients('development')
    cohort = test | dev

    # general model = step-07 predictions (model with all 100 predictors)
    gen_h = pd.read_csv(out_dir('07_all_predictors_model') / PRED_07['hcfmb_cohort'])[['patientkey', 'time_step', 'p_cal']]
    gen_s = pd.read_csv(out_dir('07_all_predictors_model') / PRED_07['stcs_all'])[['patientkey', 'time_step', 'p_cal']]
    gen_h, gen_s = (x.rename(columns={'p_cal': 'p_gen'}) for x in (gen_h, gen_s))

    rows = []
    for group in MODELLED_GROUPS:
        label = LABEL.format(group)
        print(f'\n== {group}')
        models = load_models(group, len(dfeat), len(sf))
        val = saved_ensemble(group, 'val')
        cal = fit_calibrator(val.y_prob.values, val.y_true.values, method='platt')

        # STCS test: reproduce the saved predictions
        Xs, Xd, Y, _, _, sf2, df2, pks, tss = load_sequences(PCFG.TEST_CSV, scaler=scaler, max_len=max_len,
                                                            target_col=label)
        assert sf2 == sf and df2 == dfeat
        st = U.flatten(U.ensemble_probs(models, Xd, Xs), Y, pks, tss)
        saved = saved_ensemble(group, 'test').merge(st, on=['patientkey', 'time_step'])
        diff = float((saved.y_prob - saved.p_raw).abs().max())
        print(f'  STCS test: max |recomputed - saved| = {diff:.2e} over {len(saved)} rows')
        assert len(saved) == len(st) and diff < 1e-4, 'could not reproduce the saved test predictions'

        # HCFMB cohort: absent predictors as set by the STCS cleaning rules (step 06), center averaged
        full =load_sequences(str(BRAZIL_CSV), scaler=scaler, max_len=max_len, target_col=label)
        assert full[5] == sf and full[6] == dfeat
        Xs, Xd, Y, pks, tss = U.select((full[0], full[1], full[2], full[7], full[8]), cohort)
        hc = U.flatten(U.predict_center_averaged(models, Xd, Xs, center_idx, scaler[1]), Y, pks, tss)

        h = hc.merge(gen_h, on=['patientkey', 'time_step'])
        s = st.merge(gen_s, on=['patientkey', 'time_step'])
        assert len(s) == len(st) and len(h) == len(hc), 'row mismatch with step 07'
        frames = {'HCFMB test': h[h.patientkey.isin(test)], 'HCFMB cohort': h, 'STCS test': s}

        for name, d in frames.items():
            d = d.copy()
            d['p_cal'] = cal(d.p_raw.values)
            if name in ('STCS test', 'HCFMB cohort'):
                d.to_csv(OUT / f"predictions_{group}_{name.replace(' ', '_')}.csv", index=False)
            r = evaluate(name, group, d, n_boot)
            rows.append(r)
            if 'AUROC' in r:
                print(f"  {name}: AUROC {r['AUROC']:.3f} [{r['AUROC_lo']:.3f}-{r['AUROC_hi']:.3f}]  "
                      f"general {r['general_AUROC']:.3f}  delta {r['delta_AUROC']:+.3f} "
                      f"[{r['delta_lo']:+.3f} to {r['delta_hi']:+.3f}]  positives {r['positive_months']}")

    met = pd.DataFrame(rows)
    met.to_csv(OUT / 'metrics.csv', index=False)

    def f3(r, k):
        return f"{r[k]:.3f} ({r[k + '_lo']:.3f}-{r[k + '_hi']:.3f})" if pd.notna(r.get(k)) else '-'

    tbl = pd.DataFrame([{
        'group': r['group'], 'cohort': r['cohort'] + (' *' if r['low_events'] else ''),
        'positive months / patients': f"{r['positive_months']} / {r['positive_patients']}",
        'group model AUROC': f3(r, 'AUROC'),
        'general model AUROC': f"{r['general_AUROC']:.3f}" if pd.notna(r.get('general_AUROC')) else '-',
        'Δ AUROC (group − general)': (f"{r['delta_AUROC']:+.3f} ({r['delta_lo']:+.3f} to {r['delta_hi']:+.3f})"
                                      if pd.notna(r.get('delta_AUROC')) else '-'),
        'AUPRC group / general (event rate)': (f"{r['AUPRC']:.3f} / {r['general_AUPRC']:.3f} ({r['event_rate']:.3f})"
                                               if pd.notna(r.get('AUPRC')) else '-')} for _, r in met.iterrows()])
    with open(OUT / 'report.md', 'w') as fh:
        fh.write('# Step 08 — pathogen-group models (v3.8, 108 predictors) vs the general model\n\n'
                 'Each group model is scored on its own group label: positives = months followed by an infection '
                 'of the group; negatives = all other months, including months with other bacteria (the label the '
                 'group models were trained on, as in evaluate_pathogens.py). '
                 'General model = the model with all 100 predictors (all bacteria), step-07 predictions on the '
                 'same months and label. Group models: Platt scaling frozen from STCS validation; absent inputs '
                 f'handled as in step 07 (STCS cleaning rules). 95% CIs: {n_boot} patient-clustered bootstrap resamples (paired for Δ). '
                 f'* fewer than {MIN_POS} positive months: interpret with caution.\n\n')
        fh.write(tbl.to_markdown(index=False) + '\n')
    print('\n' + (OUT / 'report.md').read_text())


if __name__ == '__main__':
    main()