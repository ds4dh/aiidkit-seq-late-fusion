"""Step 04: HCFMB cleaned with the STCS preprocessing and STCS training statistics.

The STCS cleaned files are first reproduced to check the statistics.
"""

import importlib.util
import json
import sys

import numpy as np
import pandas as pd

from ev_config import out_dir, STCS_DIR, STCS_CLEANED, FUSION_DIR
from config import features_v37 as F37

OUT = out_dir('04_cleaned')
CHECK_DIR = out_dir('04_cleaned/stcs_reproduced')
IN_03 = out_dir('03_schema')


def load_preprocess_module():
    path = FUSION_DIR / 'preprocess' / '02_run_preprocess.py'
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location('stcs_run_preprocess', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def raw_flists(cfg):
    fl = F37.raw_feature_lists()
    drop = set(cfg.FEATURES_TO_DROP)
    return {k: ([c for c in v if c not in drop] if k != 'meta' else v) for k, v in fl.items()}


def compare(a: pd.DataFrame, b: pd.DataFrame, split: str) -> dict:
    a = a.sort_values(['patientkey', 'time_step']).reset_index(drop=True)
    b = b.sort_values(['patientkey', 'time_step']).reset_index(drop=True)
    same_cols = list(a.columns) == list(b.columns)
    num = [c for c in a.columns if c != 'patientkey']
    diff = (a[num].astype(float) - b[num].astype(float)).abs().max()
    return {'split': split, 'rows_a': len(a), 'rows_b': len(b), 'same_columns_and_order': same_cols,
            'same_patientkeys': bool((a['patientkey'] == b['patientkey']).all()) if len(a) == len(b) else False,
            'max_abs_diff': float(diff.max()), 'worst_column': diff.idxmax()}


def main():
    pp = load_preprocess_module()
    cfg = pp.CFG
    flists = raw_flists(cfg)

    # 1-2. Training statistics, and reproduction of the STCS cleaned training and test files
    cfg.BASE_PATH, cfg.OUTPUT_DIR = str(STCS_DIR), str(CHECK_DIR)
    cfg.ALSO_WRITE_CSV, cfg.WRITE_POSTONLY = False, False
    stats = pp.process_file(cfg.RAW_FILES['train'], 'train', flists)
    pp.process_file(cfg.RAW_FILES['test'], 'test', flists, stats)

    checks = []
    for split in ('train', 'test'):
        mine = pd.read_parquet(CHECK_DIR / f'{split}_cleaned.parquet')
        orig = pd.read_parquet(STCS_CLEANED[split])
        checks.append(compare(mine, orig, split))
    checks = pd.DataFrame(checks)
    checks.to_csv(OUT / 'check_reproduce_stcs.csv', index=False)
    ok = bool((checks['same_columns_and_order'] & checks['same_patientkeys']
               & (checks['max_abs_diff'] < 1e-6)).all())
    with open(OUT / 'train_imputation_stats.json', 'w') as fh:
        json.dump(stats, fh, indent=1, default=float)

    # 3. HCFMB with the training statistics
    cfg.BASE_PATH, cfg.OUTPUT_DIR = str(IN_03), str(OUT)
    pp.process_file('brazil_raw.parquet', 'brazil', flists, stats)

    br = pd.read_parquet(OUT / 'brazil_cleaned.parquet')
    ref = pd.read_parquet(STCS_CLEANED['test'])
    br = br.astype(ref.dtypes.to_dict())
    br.to_parquet(OUT / 'brazil_cleaned.parquet', index=False)
    br.to_csv(OUT / 'brazil_cleaned.csv', index=False, encoding='utf-8')
    back = pd.read_csv(OUT / 'brazil_cleaned.csv', dtype=F37.dtype_map())   # as fusion/data.py reads it
    assert list(back.columns) == list(ref.columns) and back.isna().sum().sum() == 0

    sel = F37.V37_FEATURES['selected']
    used = sel['static_cat'] + sel['static_cont'] + sel['dynamic_cont'] + sel['dynamic_binary']
    desc = pd.DataFrame({'stcs_test_mean': ref[used].mean(), 'brazil_mean': br[used].mean(),
                         'stcs_test_sd': ref[used].std(), 'brazil_sd': br[used].std()})
    desc['smd'] = (desc['brazil_mean'] - desc['stcs_test_mean']) / np.sqrt(
        (desc['stcs_test_sd'] ** 2 + desc['brazil_sd'] ** 2) / 2).replace(0, np.nan)
    desc.round(3).to_csv(OUT / 'input_distribution_vs_stcs_test.csv')
    print(f'STCS cleaned files reproduced: {ok}')
    if not ok:
        raise SystemExit('STCS cleaned files NOT reproduced — see check_reproduce_stcs.csv')


if __name__ == '__main__':
    main()