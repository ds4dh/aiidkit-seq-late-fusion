"""Checks of the preprocessed files against the 'selected' feature set; prints a final verdict.

  1. No missing values
  2. Constant and near-constant predictors
  3. Static predictors constant within each patient
  4. Variation of longitudinal predictors over time
  5. Value ranges
  6. Label distribution per split
  7. Same columns in all splits and no patient in more than one split
  8. Number of predictors
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..')))
sys.path.insert(0, HERE)

from config import preprocess_config as CFG
from config.features_config import FEATURES_CONFIG
from _common import (resolve_features, all_features, section,
                     cleaned_path, per_patient_static, load_table)

import pandas as pd


def discover_indicator_columns(df):
    """Return the _monitored indicator columns of df."""
    return [c for c in df.columns if c.endswith('_monitored')]


def main():
    """Run all checks and print the verdict."""
    section(f"FINAL VALIDATION — {CFG.FEATURES_VERSION} / {CFG.SELECTED_FEATURE_KEY}")

    if CFG.SELECTED_FEATURE_KEY not in FEATURES_CONFIG[CFG.FEATURES_VERSION]:
        print(f"  ERROR: FEATURES_CONFIG['{CFG.FEATURES_VERSION}'] has no "
              f"'{CFG.SELECTED_FEATURE_KEY}' key. Add it before running validation.")
        return

    # Preprocessed files
    splits = {}
    for stage in ('train', 'validation', 'test'):
        path = cleaned_path(CFG, stage)
        if os.path.exists(path):
            splits[stage] = load_table(path)
            print(f"  {stage}: {splits[stage].shape}  ({path})")
        else:
            print(f"  WARNING: {path} not found")

    if 'train' not in splits:
        print(f"  ERROR: cannot find cleaned training CSV. "
              f"Run 02_run_preprocess.py first.")
        return

    flists = resolve_features(CFG, FEATURES_CONFIG, CFG.SELECTED_FEATURE_KEY)
    selected_feats = all_features(flists)
    static_feats   = flists['static_cat'] + flists['static_cont']
    dynamic_feats  = flists['dyn_bin'] + flists['dyn_cont']

    df = splits['train']

    indicators = discover_indicator_columns(df)
    # The _monitored columns are written to the files but are not model inputs.
    indicators_not_in_selected = []

    if indicators:
        print(f"\n  Missingness indicator columns found: {indicators}")
        if indicators_not_in_selected:
            print(f"  (Not listed in FEATURES_CONFIG['selected']; validated separately)")

    all_model_cols = selected_feats + indicators_not_in_selected

    problems = []

    # Check 1
    section("CHECK 1: NaN Audit (must be zero everywhere)")
    for name, sdf in splits.items():
        present = [c for c in all_model_cols if c in sdf.columns]
        n_nan = int(sdf[present].isna().sum().sum())
        if n_nan > 0:
            print(f"  {name}: {n_nan} NaN values")
            for col in present:
                n = int(sdf[col].isna().sum())
                if n > 0: print(f"      {col}: {n}")
            problems.append(f"NaN in {name}: {n_nan}")
        else:
            print(f"  {name}: no NaN values")

    # Check 2
    section("CHECK 2: Constant or Near-Constant Features")
    constant_other, near_constant = [], []
    for col in all_model_cols:
        if col not in df.columns: continue
        vc = df[col].value_counts(normalize=True)
        if len(vc) == 0: continue
        top_pct = vc.iloc[0] * 100
        if top_pct == 100:
            constant_other.append(col)
        elif top_pct >= 99.5:
            near_constant.append((col, top_pct, vc.index[0]))

    if constant_other:
        for col in constant_other:
            print(f"  CONSTANT: {col}")
        problems.append(f"{len(constant_other)} constant feature(s)")
    if near_constant:
        print()
        for col, pct, val in near_constant:
            print(f"  NEAR-CONSTANT: {col} — {pct:.2f}% = {val}")
    if not (constant_other or near_constant):
        print("  None found.")

    # Check 3
    section("CHECK 3: Static Feature Consistency")

    inconsistent = []
    for col in static_feats:
        if col not in df.columns: continue
        n_bad = int(df.groupby('patientkey')[col].nunique().gt(1).sum())
        if n_bad > 0:
            inconsistent.append((col, n_bad))
            print(f"  {col}: {n_bad} patients with varying values")
    if not inconsistent:
        print("  All static features consistent within patients.")
    else:
        problems.append(f"{len(inconsistent)} inconsistent static features")

    # Check 4
    section("CHECK 4: Dynamic Feature Temporal Variation")
    any_found = False
    for col in dynamic_feats + indicators_not_in_selected:
        if col not in df.columns: continue
        has_var = df.groupby('patientkey')[col].nunique()
        n_vary = int((has_var > 1).sum())
        n_total = len(has_var)
        pct = 100.0 * n_vary / max(n_total, 1)
        if pct == 0:
            print(f"  {col}: NEVER varies — effectively static")
            any_found = True
        elif pct < 5:
            print(f"  {col}: varies for only {pct:.1f}% of patients ({n_vary}/{n_total})")
            any_found = True
    if not any_found:
        print("  All dynamic features vary for ≥5% of patients.")

    # Check 5
    section("CHECK 5: Value Range Summary")
    print(f"  Dynamic continuous:")
    print(f"    {'Feature':<55} {'Min':>10} {'Max':>10} {'Mean':>10} {'Std':>10} {'Unique':>8}")
    print(f"    {'-'*55} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*8}")
    for col in flists['dyn_cont']:
        if col not in df.columns: continue
        v = df[col]
        print(f"    {col:<55} {v.min():>10.2f} {v.max():>10.2f} {v.mean():>10.2f} "
              f"{v.std():>10.2f} {v.nunique():>8}")
    if flists['static_cont']:
        print(f"\n  Static continuous (per-patient):")
        df_s = per_patient_static(df)
        for col in flists['static_cont']:
            if col not in df.columns: continue
            v = df_s[col]
            print(f"    {col:<55} {v.min():>10.2f} {v.max():>10.2f} {v.mean():>10.2f} "
                  f"{v.std():>10.2f} {v.nunique():>8}")
    if indicators_not_in_selected:
        print(f"\n  Missingness indicators:")
        for col in indicators_not_in_selected:
            v = df[col]
            print(f"    {col:<55} {100*v.mean():>8.2f}% measured")

    # Check 6
    section("CHECK 6: Label Distribution")
    label_col = next((c for c in flists['meta'] if c.startswith('label_')), None)
    if label_col:
        for name, sdf in splits.items():
            if label_col not in sdf.columns: continue
            vc = sdf[label_col].value_counts()
            n_pos, n_neg = int(vc.get(1, 0)), int(vc.get(0, 0))
            n_cens = int(vc.get(-100, 0))
            total = n_pos + n_neg
            print(f"  {name}: pos={n_pos} ({100.0*n_pos/total:.2f}%) | "
                  f"neg={n_neg} ({100.0*n_neg/total:.2f}%) | "
                  f"censored(-100)={n_cens} | "
                  f"pos_weight={n_neg/max(n_pos,1):.1f} | "
                  f"patients={sdf['patientkey'].nunique()}")
            other = set(int(v) for v in vc.index) - {0, 1, -100}
            if other:
                print(f"    UNEXPECTED label values: {sorted(other)}")
                problems.append(f"unexpected label values in {name}: {sorted(other)}")

    # Check 7
    section("CHECK 7: Cross-Split Consistency")
    train_cols = list(splits['train'].columns)
    for name in ('validation', 'test'):
        if name not in splits: continue
        if list(splits[name].columns) == train_cols:
            print(f"  train vs {name}: identical columns and order")
        else:
            print(f"  train vs {name}: DIFFER")
            diff = set(train_cols).symmetric_difference(set(splits[name].columns))
            if diff:
                print(f"    Differences: {diff}")
            problems.append(f"Column mismatch: train vs {name}")
    train_pats = set(splits['train']['patientkey'].unique())
    for name in ('validation', 'test'):
        if name not in splits: continue
        overlap = train_pats & set(splits[name]['patientkey'].unique())
        if overlap:
            print(f"  train vs {name}: {len(overlap)} overlapping patients")
            problems.append(f"Patient overlap: train vs {name}")
        else:
            print(f"  train vs {name}: no patient overlap")

    # Check 8
    section("CHECK 8: Feature Count Summary")
    n_meta  = len([c for c in flists['meta']        if c in df.columns])
    n_scat  = len([c for c in flists['static_cat']  if c in df.columns])
    n_scont = len([c for c in flists['static_cont'] if c in df.columns])
    n_dbin  = len([c for c in flists['dyn_bin']     if c in df.columns])
    n_dcont = len([c for c in flists['dyn_cont']    if c in df.columns])
    n_ind   = len(indicators_not_in_selected)
    n_ind_in_sel = len([c for c in indicators if c in selected_feats])

    print(f"  Meta:                          {n_meta}")
    print(f"  Static Categorical:            {n_scat}")
    print(f"  Static Continuous:             {n_scont}")
    print(f"  Dynamic Binary:                {n_dbin}")
    print(f"  Dynamic Continuous:            {n_dcont}")
    print(f"  Missingness indicators (auto): {n_ind}")
    if n_ind_in_sel:
        print(f"  Missingness indicators (in 'selected'): {n_ind_in_sel}")
    print(f"  ───────────────────")
    print(f"  Total features consumed by model: {n_scat + n_scont + n_dbin + n_dcont + n_ind}")
    print(f"  Total columns in CSV:             {len(df.columns)}")

    # Predictors without variation in the training set
    section("PRUNE CANDIDATES for FEATURES_CONFIG['v3.7']['selected']")
    prune = constant_other + [c for c, _, _ in near_constant]
    if prune:
        print(f"  {len(prune)} column(s) carry (almost) no information in train.")
        print(f"  Drop them from 'selected' in features_v37.py if you want a leaner")
        print(f"  model — a constant column is dead weight, not a correctness problem.\n")
        for col in prune:
            print(f"    {col!r},")
    else:
        print("  None — every selected feature varies in train.")

    # Verdict
    section("VERDICT")
    if problems:
        print(f"  {len(problems)} issue(s):")
        for p in problems:
            print(f"    → {p}")
        print(f"\n  Fix before training.")
    else:
        print(f"  DATA IS READY FOR TRAINING")
        print(f"  {n_scat + n_scont + n_dbin + n_dcont + n_ind} features, no issues detected.")


if __name__ == '__main__':
    main()