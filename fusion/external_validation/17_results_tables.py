"""Step 17: result tables of the external validation (appendix tables 17-20), from the saved predictions.
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from ev_config import out_dir, PRED_07, STCS38_DIR, TARGET_COL
from brazil_io import patients, dev_inner_split
from ev_metrics import auc_ci, auc_diff_ci, cluster_bootstrap, calibration_slope, calibration_in_the_large

from fusion_config import SEEDS
from calibration import fit_calibrator

OUT = out_dir('17_results_tables')
S = {k: out_dir(v) for k, v in {'07': '07_all_predictors_model', '08': '08_all_predictors_group_models',
                                 '09': '09_shared_predictors_model', '10': '10_shared_predictors_finetune',
                                 '11': '11_shared_predictors_group_models', '12': '12_shared_predictors_group_models_hcfmb',
                                 '13': '13_shared_predictors_group_finetune'}.items()}
KEYS = ['patientkey', 'time_step']
GROUPS = ['enterobacterales', 'gram_positive', 'clostridium', 'gn_nonfermenters']
OUTCOMES = ['any'] + GROUPS
NAMES = {'any': 'Any bacterial infection', 'enterobacterales': 'Enterobacterales',
         'gram_positive': 'Gram-positive bacteria', 'clostridium': 'Clostridium',
         'gn_nonfermenters': 'Gram-negative non-fermenters'}
LABEL = {'any': TARGET_COL, **{g: f'label_infection_grp_{g}_0030d' for g in GROUPS}}
N_PRED = {'any': (100, 42), **{g: (108, 50) for g in GROUPS}}


# A  Events per split

def events_per_split():
    cols = KEYS + list(LABEL.values())
    parts = {}
    for name, file in [('STCS train', 'train'), ('STCS validation', 'validation'), ('STCS test', 'test')]:
        parts[name] = pd.read_parquet(STCS38_DIR / 'processed_cleaned' / f'{file}_cleaned.parquet', columns=cols)
    hc = pd.read_parquet(out_dir('06_pathogen_dataset') / 'brazil_v38_cleaned.parquet', columns=cols)
    inner = dev_inner_split()
    for name, keys in [('HCFMB train', set(inner.patientkey[inner.inner == 'fit'])),
                       ('HCFMB validation', set(inner.patientkey[inner.inner == 'inner_val'])),
                       ('HCFMB test', patients('test'))]:
        parts[name] = hc[hc.patientkey.isin(keys)]
        assert parts[name].patientkey.nunique() == len(keys), name
    rows = []
    for name, d in parts.items():
        lab = d[d[TARGET_COL].isin([0, 1])]
        r = {'split': name, 'patients': lab.patientkey.nunique(), 'patient_months': len(lab)}   # patients with a labelled month
        for o, c in LABEL.items():
            r[f'{o}_months'] = int((d[c] == 1).sum())
            r[f'{o}_patients'] = d.loc[d[c] == 1, 'patientkey'].nunique()
        rows.append(r)
    return pd.DataFrame(rows)


# G  Cohort characteristics (appendix table 17)

def cohort_characteristics(ev):
    """Baseline variables per set (step 05 definitions), patients with a labelled month."""
    from ev_config import STCS_RAW, STCS_CLEANED
    spec = importlib.util.spec_from_file_location('s05', Path(__file__).with_name('05_select_and_split.py'))
    s05 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s05)
    hc = s05.patient_table(pd.read_parquet(s05.IN_03 / 'brazil_raw.parquet'),
                           pd.read_parquet(s05.IN_04 / 'brazil_cleaned.parquet'))
    st_clean = pd.read_parquet(STCS_CLEANED['test'])
    st_raw = pd.read_parquet(STCS_RAW['test'])
    st = s05.patient_table(st_raw[st_raw.patientkey.isin(st_clean.patientkey.unique())], st_clean)
    inner = dev_inner_split()
    sets = {'STCS test': st,
            'HCFMB train': hc[hc.index.isin(set(inner.patientkey[inner.inner == 'fit']))],
            'HCFMB validation': hc[hc.index.isin(set(inner.patientkey[inner.inner == 'inner_val']))],
            'HCFMB test': hc[hc.index.isin(patients('test'))]}
    sets = {k: t[t.patient_months > 0] for k, t in sets.items()}
    e = ev.set_index('split')
    med = lambda x: f'{x.median():.1f} [{x.quantile(0.25):.1f}–{x.quantile(0.75):.1f}]'
    npct = lambda x: f'{int(x.sum()):,} ({100 * x.mean():.1f})'
    cols, missing = {}, {}
    for name, t in sets.items():
        assert len(t) == e.loc[name, 'patients'], (name, len(t), e.loc[name, 'patients'])
        c = {'Patients': f'{len(t):,}', 'Patient-months': f"{e.loc[name, 'patient_months']:,}",
             'Age at transplantation, years': med(t.age), 'Female sex': npct(t.female),
             'Living donor': npct(t.living_donor), 'Cold ischemia time, hours': med(t.cold_ischemia_h),
             'Previous transplantation': npct(t.re_transplant), 'Follow-up, years': med(t.followup_years)}
        for o in OUTCOMES:
            c[NAMES[o]] = f"{e.loc[name, f'{o}_months']:,} ({e.loc[name, f'{o}_patients']:,})"
        cols[name] = c
        missing[name] = t[['age', 'cold_ischemia_h']].isna().sum().to_dict()
    return pd.DataFrame(cols), pd.DataFrame(missing)


# Predictions (columns patientkey, time_step, y_true, p)

def ens(pdir, cohort):
    files = [pdir / f'seed{s}_{cohort}.csv' for s in SEEDS]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise SystemExit(f'Missing {missing[0]}: run that step first.')
    d = pd.concat([pd.read_csv(f) for f in files])
    return d.groupby(KEYS, as_index=False, sort=False).agg(y_true=('y_true', 'first'), p=('y_prob', 'mean'))


def keep(d, col, cohort=None, keys=None):
    if cohort is not None:
        d = d[d.cohort == cohort]
    if keys is not None:
        d = d[d.patientkey.isin(keys)]
    return d[KEYS + ['y_true', col]].rename(columns={col: 'p'}).reset_index(drop=True)


def all_predictors(o, where):
    """Unchanged model with all predictors (100 / 108 predictors) on 'stcs_test', 'hcfmb_test' or 'hcfmb_cohort'."""
    if o == 'any':
        f = PRED_07['stcs_all'] if where == 'stcs_test' else PRED_07['hcfmb_cohort']
        d = pd.read_csv(S['07'] / f)
    else:
        part = 'STCS_test' if where == 'stcs_test' else 'HCFMB_cohort'
        d = pd.read_csv(S['08'] / f'predictions_{o}_{part}.csv')
    return keep(d, 'p_cal', keys=patients('test') if where == 'hcfmb_test' else None)


def shared(o, where):
    """Shared-predictor model trained on STCS only (42 / 50), unchanged, on 'stcs_test' or 'hcfmb_test'."""
    if o == 'any':
        return keep(pd.read_csv(S['09'] / 'predictions_shared42_STCS_only.csv'), 'p_raw', cohort=where)
    return keep(pd.read_csv(S['11'] / o / f'predictions_{where}.csv'), 'p_raw')


def finetuned(o):
    """Shared-predictor model fine-tuned on HCFMB (steps 10 / 13), HCFMB test."""
    if o == 'any':
        return keep(pd.read_csv(S['10'] / 'predictions_all_weights.csv'), 'p_cal', cohort='hcfmb_test')
    return ens(S['13'] / o / 'predictions', 'hcfmb_test')


def scratch(o):
    """Shared-predictor model trained from scratch on HCFMB only (steps 09 / 12), HCFMB test."""
    if o == 'any':
        return keep(pd.read_csv(S['09'] / 'predictions_shared42_HCFMB_only.csv'), 'p_cal', cohort='hcfmb_test')
    return ens(S['12'] / o / 'predictions', 'hcfmb_test')


def finetuned_stcs(o):
    """Fine-tuned shared-predictor model on the STCS test set."""
    if o == 'any':
        return keep(pd.read_csv(S['10'] / 'predictions_all_weights.csv'), 'p_raw', cohort='stcs_test')
    return ens(S['13'] / o / 'predictions', 'stcs_test')


ZS, SCR, FT = 'zero-shot (STCS only)', 'trained from scratch (HCFMB only)', 'fine-tuned'


def calibrated(o, model, cohort):
    """Platt-scaled predictions of a shared-predictor model: zero-shot = Platt on STCS validation (steps 09 /
    11); from scratch and fine-tuned = Platt on the 160 HCFMB validation patients (steps 09 / 10 / 12 / 13)."""
    if o == 'any':
        f = {ZS: S['09'] / 'predictions_shared42_STCS_only.csv', SCR: S['09'] / 'predictions_shared42_HCFMB_only.csv',
             FT: S['10'] / 'predictions_all_weights.csv'}[model]
        return keep(pd.read_csv(f), 'p_cal', cohort=cohort)
    if model == ZS:
        return keep(pd.read_csv(S['11'] / o / f'predictions_{cohort}.csv'), 'p_cal')
    pdir = S['12' if model == SCR else '13'] / o / 'predictions'
    val, d = ens(pdir, 'hcfmb_val'), ens(pdir, cohort)
    assert not set(val.patientkey) & patients('test')
    cal = fit_calibrator(val.p.values, val.y_true.values, method='platt')
    return d.assign(p=cal(d.p.values))


def scaled_brier(y, p):
    return 1 - np.mean((p - y) ** 2) / (y.mean() * (1 - y.mean()))


def calibration_row(d, n_boot):
    y, p = d.y_true.values.astype(float), d.p.values
    fn = lambda x: {'slope': calibration_slope(x.y_true.values, x.p.values),
                    'CITL': calibration_in_the_large(x.y_true.values, x.p.values),
                    'sBrier': scaled_brier(x.y_true.values.astype(float), x.p.values)}
    ci = cluster_bootstrap(d[['patientkey', 'y_true', 'p']], fn, n_boot=n_boot)
    point = fn(d)
    out = {'O_E': y.mean() / p.mean(), 'positive_months': int(y.sum()), 'patients': d.patientkey.nunique()}
    for k in point:
        out.update({k: point[k], f'{k}_lo': ci[k][0], f'{k}_hi': ci[k][1]})
    return out


# AUROC

def pair(a, b, what):
    d = a.merge(b, on=KEYS, suffixes=('_a', '_b'), validate='one_to_one')
    assert len(d) == len(a) == len(b), f'{what}: the two models have different patient-months'
    assert (d.y_true_a == d.y_true_b).all(), f'{what}: labels differ'
    return d


def auroc(d, n_boot):
    a, lo, hi = auc_ci(d.y_true.values, d.p.values, d.patientkey.values, n_boot)
    return {'AUROC': a, 'lo': lo, 'hi': hi, 'patients': d.patientkey.nunique(),
            'positive_months': int(d.y_true.sum()), 'positive_patients': d.loc[d.y_true == 1, 'patientkey'].nunique()}


def diff(a, b, what, n_boot):
    d = pair(a, b, what)
    _, _, x, lo, hi = auc_diff_ci(d.y_true_a.values, d.p_a.values, d.p_b.values, d.patientkey.values, n_boot)
    return {'AUROC': x, 'lo': lo, 'hi': hi}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-boot', type=int, default=1000)
    args = ap.parse_args()
    nb = args.n_boot

    ev = events_per_split()
    ev.to_csv(OUT / 'events_per_split.csv', index=False)
    coh, coh_missing = cohort_characteristics(ev)
    coh.to_csv(OUT / 'cohort.csv')
    coh_missing.to_csv(OUT / 'cohort_missing.csv')
    rows, cal = [], []
    rec = lambda table, o, model, cohort, r: rows.append({'table': table, 'outcome': o, 'model': model,
                                                          'cohort': cohort, **r})
    for o in OUTCOMES:
        print(f'== {o}')
        # B  model with all predictors unchanged
        r = {w: auroc(all_predictors(o, w), nb) for w in ('stcs_test', 'hcfmb_test', 'hcfmb_cohort')}
        for w, x in r.items():
            rec('B', o, f'all predictors ({N_PRED[o][0]})', w, x)
        # C  trained from scratch on HCFMB
        allp, scr = all_predictors(o, 'hcfmb_test'), scratch(o)
        rs, dd = auroc(scr, nb), diff(scr, allp, f'{o} scratch vs all predictors', nb)
        rec('C', o, f'HCFMB from scratch ({N_PRED[o][1]})', 'hcfmb_test', rs)
        rec('C', o, 'difference from scratch − all predictors', 'hcfmb_test', dd)
        # D  shared-predictor models: STCS, HCFMB unchanged, fine-tuned
        st, un, ft = shared(o, 'stcs_test'), shared(o, 'hcfmb_test'), finetuned(o)
        rst, run, rft = auroc(st, nb), auroc(un, nb), auroc(ft, nb)
        dd = diff(ft, un, f'{o} fine-tuned vs unchanged', nb)
        for m, c, x in [('shared predictors, STCS only', 'stcs_test', rst), ('shared predictors, STCS only', 'hcfmb_test', run),
                        ('shared predictors, fine-tuned', 'hcfmb_test', rft), ('difference fine-tuned − unchanged', 'hcfmb_test', dd)]:
            rec('D', o, m, c, x)
        # E  fine-tuned model on the STCS test set
        pair(un, scr, f'{o} zero-shot vs scratch'); pair(un, ft, f'{o} zero-shot vs fine-tuned')
        rfs = auroc(finetuned_stcs(o), nb)
        rec('E', o, 'shared predictors, fine-tuned', 'stcs_test', rfs)
        # F  calibration after post-hoc Platt scaling
        for model, cohort in [(ZS, 'stcs_test'), (ZS, 'hcfmb_test'), (SCR, 'hcfmb_test'), (FT, 'hcfmb_test')]:
            d = calibrated(o, model, cohort)
            pair(d, st if cohort == 'stcs_test' else un, f'{o} {model} calibrated')
            c = calibration_row(d, nb)
            cal.append({'outcome': o, 'model': model, 'cohort': cohort, **c})
        print(f"   all-predictor STCS {r['stcs_test']['AUROC']:.3f}, HCFMB test {r['hcfmb_test']['AUROC']:.3f}, "
              f"cohort {r['hcfmb_cohort']['AUROC']:.3f} | scratch {rs['AUROC']:.3f} | "
              f"shared: STCS {rst['AUROC']:.3f}, HCFMB {run['AUROC']:.3f} -> fine-tuned {rft['AUROC']:.3f}")

    pd.DataFrame(rows).to_csv(OUT / 'auroc.csv', index=False)
    pd.DataFrame(cal).to_csv(OUT / 'calibration.csv', index=False)


if __name__ == '__main__':
    main()