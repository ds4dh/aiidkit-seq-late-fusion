"""Step 06: HCFMB with the pathogen-group predictors and labels, cleaned as the STCS v3.8 data.

The STCS v3.8 cleaned files are first reproduced to check the statistics.
"""

import importlib.util
import sys

import numpy as np
import pandas as pd

from ev_config import out_dir, EV_DIR, REPO_DIR, STCS38_DIR, TARGET_COL, WINDOW_DAYS
from brazil_io import load_visits, load_agent_types, eligible, load_split
from pathogens import MODELLED_GROUPS, AGENT_TO_GROUP, check_complete, episode_starts
from crosswalk import check_complete as check_crosswalk
from config import features_v38 as F38

OUT = out_dir('06_pathogen_dataset')
CHECK_DIR = out_dir('06_pathogen_dataset/stcs_reproduced')
IN_03 = out_dir('03_schema')
PREPROCESS_V38 = REPO_DIR / 'fusion_pathogens' / 'preprocess' / 'run_preprocess.py'
FEAT = 'InfGrp_{}_Last30d'
LABEL = 'label_infection_grp_{}_0030d'


def _load(name, path):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S03 = _load('s03', EV_DIR / '03_build_stcs_schema.py')


def group_columns(v, types, g):
    """Per patient-month: the 4 group-history flags and the 4 group labels."""
    out = g[['patientkey', 'time_step', 'obs_end_days', 'L']].copy()

    ex = v[['patientkey', 'n', 'agents']].explode('agents').dropna()
    ex = ex[ex['agents'].map(types) == 'Bacteria'].assign(group=lambda d: d['agents'].map(AGENT_TO_GROUP))
    for grp in MODELLED_GROUPS:
        keys = set(zip(ex.loc[ex.group == grp, 'patientkey'], ex.loc[ex.group == grp, 'n']))
        out[FEAT.format(grp)] = [int((p, t) in keys) for p, t in zip(out.patientkey, out.time_step)]

    starts = episode_starts(v, types, S03.EPISODE_GAP_DAYS)
    for grp in MODELLED_GROUPS:
        days = starts[starts.group == grp].groupby('patientkey')['day'].apply(np.array).to_dict()
        lab = np.zeros(len(out), dtype=int)
        for i, (pk, d0, last) in enumerate(zip(out.patientkey, out.obs_end_days, out.L)):
            ds = days.get(pk)
            if ds is not None and ((ds > d0) & (ds <= min(d0 + WINDOW_DAYS, last))).any():
                lab[i] = 1
            elif d0 + WINDOW_DAYS > last:
                lab[i] = -100
        out[LABEL.format(grp)] = lab
    return out.drop(columns=['obs_end_days', 'L'])


def raw_flists(cfg):
    fl = F38.raw_feature_lists()
    drop = set(cfg.FEATURES_TO_DROP)
    return {k: ([c for c in v if c not in drop] if k != 'meta' else v) for k, v in fl.items()}


def compare(a, b, split):
    a = a.sort_values(['patientkey', 'time_step']).reset_index(drop=True)
    b = b.sort_values(['patientkey', 'time_step']).reset_index(drop=True)
    num = [c for c in a.columns if c != 'patientkey']
    diff = (a[num].astype(float) - b[num].astype(float)).abs().max()
    return {'split': split, 'rows_a': len(a), 'rows_b': len(b), 'same_columns_and_order': list(a.columns) == list(b.columns),
            'same_patientkeys': bool((a.patientkey == b.patientkey).all()) if len(a) == len(b) else False,
            'max_abs_diff': float(diff.max()), 'worst_column': diff.idxmax()}


def main():
    check_crosswalk('v3.8')
    types = load_agent_types()
    check_complete(types)

    # 1. v3.8 raw file
    v_all = load_visits()
    el = eligible(v_all)
    v = S03.prepare_visits(v_all[v_all.patientkey.isin(el[el].index)].copy(), types)
    g = S03.build_grid(v)
    raw37 = pd.read_parquet(IN_03 / 'brazil_raw.parquet')
    grp = group_columns(v, types, g)
    raw38 = raw37.merge(grp, on=['patientkey', 'time_step'], how='left', validate='one_to_one')
    assert raw38[[FEAT.format(x) for x in MODELLED_GROUPS]].notna().all().all()
    for x in MODELLED_GROUPS:                         # a group episode is always a bacterial episode
        assert (raw38.loc[raw38[LABEL.format(x)] == 1, TARGET_COL] == 1).all(), x
        assert (raw38.loc[raw38[TARGET_COL] == -100, LABEL.format(x)] == -100).all(), x
    fl = F38.raw_feature_lists()
    cols = fl['meta'] + fl['static_cat'] + fl['static_cont'] + fl['dyn_bin'] + fl['dyn_cont']
    missing = [c for c in cols if c not in raw38.columns]
    assert not missing, missing
    raw38[cols].to_parquet(OUT / 'brazil_v38_raw.parquet', index=False)

    # 2. v3.8 training statistics + reproduction check
    pp = _load('stcs_run_preprocess_v38', PREPROCESS_V38)
    cfg = pp.CFG
    assert cfg.FEATURES_VERSION == 'v3.8'
    flists = raw_flists(cfg)
    cfg.BASE_PATH, cfg.OUTPUT_DIR = str(STCS38_DIR), str(CHECK_DIR)
    cfg.ALSO_WRITE_CSV, cfg.WRITE_POSTONLY = False, False
    stats = pp.process_file(cfg.RAW_FILES['train'], 'train', flists)
    pp.process_file(cfg.RAW_FILES['test'], 'test', flists, stats)
    checks = pd.DataFrame([compare(pd.read_parquet(CHECK_DIR / f'{s}_cleaned.parquet'),
                                   pd.read_parquet(STCS38_DIR / 'processed_cleaned' / f'{s}_cleaned.parquet'), s)
                           for s in ('train', 'test')])
    checks.to_csv(OUT / 'check_reproduce_stcs_v38.csv', index=False)
    ok = bool((checks.same_columns_and_order & checks.same_patientkeys & (checks.max_abs_diff < 1e-6)).all())

    # 3. HCFMB with the v3.8 training statistics
    cfg.BASE_PATH, cfg.OUTPUT_DIR = str(OUT), str(OUT)
    pp.process_file('brazil_v38_raw.parquet', 'brazil_v38', flists, stats)
    br = pd.read_parquet(OUT / 'brazil_v38_cleaned.parquet')
    ref = pd.read_parquet(STCS38_DIR / 'processed_cleaned' / 'test_cleaned.parquet')
    br = br.astype(ref.dtypes.to_dict())
    br.to_parquet(OUT / 'brazil_v38_cleaned.parquet', index=False)
    br.to_csv(OUT / 'brazil_v38_cleaned.csv', index=False, encoding='utf-8')
    back = pd.read_csv(OUT / 'brazil_v38_cleaned.csv', dtype=F38.dtype_map())
    assert list(back.columns) == list(ref.columns) and back.isna().sum().sum() == 0

    # summary: groups in HCFMB (by split role) and STCS test
    roles = load_split().set_index('patientkey')['role']
    br['role'] = br.patientkey.map(roles)
    rows = []
    for x in MODELLED_GROUPS:
        lab, ft = LABEL.format(x), FEAT.format(x)
        for name, d in [('STCS test', ref), ('HCFMB test', br[br.role == 'test']),
                        ('HCFMB development', br[br.role == 'development']),
                        ('HCFMB cohort', br[br.role.isin(['test', 'development'])])]:
            valid = d[d[lab].isin([0, 1])]
            rows.append({'group': x, 'cohort': name, 'patients': d.patientkey.nunique(),
                         'positive_months': int((valid[lab] == 1).sum()),
                         'positive_patients': valid.loc[valid[lab] == 1, 'patientkey'].nunique(),
                         'positive_rate_%': round(100 * valid[lab].mean(), 3),
                         'months_with_group_history_flag_%': round(100 * d[ft].mean(), 3)})
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / 'group_summary.csv', index=False)

    with open(OUT / 'report.md', 'w') as fh:
        fh.write('# Step 06 — HCFMB in the v3.8 format of the pathogen-group models\n\n')
        fh.write(f'Original STCS v3.8 cleaned files reproduced exactly: **{ok}**\n\n'
                 + checks.to_markdown(index=False) + '\n\n')
        fh.write(f'- HCFMB v3.8 cleaned: {br.patientkey.nunique()} transplants (all eligible; select with the '
                 f'step-05 split), {len(br)} rows, {br.shape[1] - 1} columns, same order as STCS v3.8\n\n')
        fh.write('## Pathogen groups (labelled months; history flag = share of all months)\n\n'
                 + summ.to_markdown(index=False) + '\n')
    print((OUT / 'report.md').read_text())
    if not ok:
        raise SystemExit('STCS v3.8 cleaned files NOT reproduced — see check_reproduce_stcs_v38.csv')


if __name__ == '__main__':
    main()