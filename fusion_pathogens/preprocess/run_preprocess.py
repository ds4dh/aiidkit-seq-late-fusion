"""Preprocessing of the raw splits for the pathogen-specific models (feature set v3.8).

The input files are written by add_group_labels.py.

All statistics are computed on the training set and applied unchanged to validation and test.
Steps, in order:
  1. Exclude EXCLUDE_PATIENTS and limit follow-up to 3,600 days.
  2. Replace the missing-value code -9999 with NaN.
  3. Replace static predictors recorded per window with the patient's earliest value.
  4. Set values outside physiologically plausible ranges to missing.
  5. Add pre-transplant creatinine as a static predictor.
  6. Set the code -1 of ordinal static predictors to missing and add a _missing flag.
  7. Add a _monitored indicator and the time since the last measurement (_dt) for sparse predictors,
     and the time since the last infection with each pathogen group (_dt of InfGrp_<group>_Last30d).
  8. Remove pre-transplant values of the predictors in PRETX_FFILL_BLOCK.
  9. Apply log1p to LOG_TRANSFORM_FEATURES.
 10. Impute: longitudinal binary with 0, static continuous with the training median,
     static categorical with the training mode or -1, and longitudinal continuous by
     carrying the last earlier value forward or, if none exists, with the training mean.
 11. Write the files with the column order of features_v38.column_order().

Censored time steps keep the label -100 and are excluded from training and evaluation.
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..')))
sys.path.insert(0, HERE)

from config import preprocess_config_v38 as CFG
from config import features_v38 as F38
from config.features_v38 import EXCLUDE_PATIENTS
from _common import (all_features, load_table, write_table,
                     cleaned_path, postonly_path, per_patient_static)


# Plausible ranges

def enforce_plausible_range(df, verbose=True):
    """Set values outside the physiologically plausible ranges to NaN; they are then imputed."""
    total = 0
    for ranges in (CFG.PLAUSIBLE_RANGES_DYNAMIC, CFG.PLAUSIBLE_RANGES_STATIC):
        for col, bounds in ranges.items():
            if col not in df.columns:
                continue
            pmin, pmax = bounds.get('min'), bounds.get('max')
            bad = pd.Series(False, index=df.index)
            if pmin is not None:
                bad |= df[col] < pmin
            if pmax is not None:
                bad |= df[col] > pmax
            n = int(bad.sum())
            if n:
                df.loc[bad, col] = np.nan
                total += n
                if verbose:
                    print(f"      {col}: {n} impossible value(s) -> NaN")
    if verbose:
        print(f"      Total values set to NaN: {total}")
    return df


# Pre-transplant static predictors

def add_pretx_statics(df):
    """Add the values of the pre-transplant window (obs_end_days <= 0) as static predictors.

    Missing values are imputed later with the other static continuous predictors.
    """
    pretx_rows = df[df['obs_end_days'] <= 0]
    if pretx_rows.empty:
        print("    WARNING: no obs_end_days <= 0 rows — pretx_* statics will be all-NaN")
    src = pretx_rows.drop_duplicates('patientkey').set_index('patientkey')
    for source_col, new_col in CFG.PRETX_STATIC_SOURCES.items():
        if source_col not in df.columns:
            print(f"    WARNING: pretx source '{source_col}' absent; '{new_col}' will be NaN")
            df[new_col] = np.nan
            continue
        df[new_col] = df['patientkey'].map(src[source_col])
        cover = 100.0 * df.drop_duplicates('patientkey')[new_col].notna().mean()
        print(f"    {new_col}: {cover:.1f}% of patients have a pre-transplant value")
    return df


# Ordinal static predictors

def fix_ordinal_statics(df, verbose=True):
    """Set the code -1 of ordinal static predictors to NaN and add a <col>_missing flag."""
    for c in CFG.ORDINAL_STATIC_FEATURES:
        if c not in df.columns:
            continue
        miss = df[c].isna() | (df[c] == CFG.STATIC_MISSING_CODE)
        df[c + F38.MISSING_SUFFIX] = miss.astype('int8')
        df.loc[miss, c] = np.nan
        if verbose and miss.any():
            pct = 100.0 * df.drop_duplicates('patientkey')[c + F38.MISSING_SUFFIX].mean()
            print(f"    {c}: {pct:.1f}% of patients missing -> NaN + flag")
    return df


# Imputation statistics (training set)

def compute_imputation_stats(df, flists):
    """Return the imputation statistics of the training set.

    The input must already be range-checked and log1p-transformed.
    Static predictors are summarized with one row per patient.
    """
    stats = {'static_cont_median': {}, 'static_cat_mode': {},
             'dynamic_cont_mean': {}}

    df_static_src = per_patient_static(df)

    for c in flists['static_cont']:
        if c not in df_static_src.columns:
            continue
        stats['static_cont_median'][c] = (
            0 if df_static_src[c].isna().all() else float(df_static_src[c].median()))

    for c in flists['static_cat']:
        if c not in df_static_src.columns:
            continue
        if c in CFG.CATEGORICAL_USE_MISSING_CODE or df_static_src[c].isna().all():
            stats['static_cat_mode'][c] = CFG.STATIC_MISSING_CODE
        else:
            stats['static_cat_mode'][c] = df_static_src[c].mode().iloc[0]

    for c in flists['dyn_cont']:
        if c not in df.columns:
            continue
        stats['dynamic_cont_mean'][c] = 0 if df[c].isna().all() else float(df[c].mean())

    # Statistics of log1p predictors must be on the log scale.
    for c in CFG.LOG_TRANSFORM_FEATURES:
        if c in stats['dynamic_cont_mean'] and stats['dynamic_cont_mean'][c] > 50:
            raise ValueError(
                f"compute_imputation_stats: '{c}' has mean "
                f"{stats['dynamic_cont_mean'][c]:.2f} but is in LOG_TRANSFORM_FEATURES. "
                f"The input was not log1p-transformed. Check df_for_stats in process_file.")

    return stats


# Imputation of longitudinal continuous predictors

def impute_dynamic_continuous(df, flists, global_means):
    """Carry the last earlier value forward per patient, then fill the rest with the training mean.

    Only earlier values are used, so no future information enters a time step.
    """
    df = df.sort_values(['patientkey', 'time_step']).reset_index(drop=True)
    dyn_cont = [c for c in flists['dyn_cont'] if c in df.columns]
    if not dyn_cont:
        return df

    df[dyn_cont] = df.groupby('patientkey')[dyn_cont].ffill()

    for c in dyn_cont:
        df[c] = df[c].fillna(global_means.get(c, 0))

    return df


# Missingness indicators and time since last measurement

def add_missingness_indicators(df):
    """Add <col>_monitored: 1 if the predictor was measured in the window. Runs before imputation."""
    post = df['obs_end_days'] > 0
    for c in CFG.ADD_MISSINGNESS_INDICATOR:
        if c in df.columns:
            obs = df[c].notna()
            if c in CFG.PRETX_FFILL_BLOCK:
                obs &= post
            df[c + F38.MONITORED_SUFFIX] = obs.astype('int8')
    return df


def add_time_since_last(df):
    """Add <col>_dt: log1p of the windows since the last measurement. Runs before imputation.

    For EVENT_DT_FEATURES (binary infection flags), it counts the windows since the last window with the flag = 1.
    The value is 0 in a window with a measurement or event and log1p(t + 1) before the first one.
    """
    df = df.sort_values(['patientkey', 'time_step']).reset_index(drop=True)
    for c in CFG.ADD_TIME_SINCE_LAST:
        if c not in df.columns:
            continue
        # Binary event flags are never missing; 'observed' means the event occurred.
        observed = (df[c] == 1) if c in CFG.EVENT_DT_FEATURES else df[c].notna()
        if c in CFG.PRETX_FFILL_BLOCK:
            observed &= (df['obs_end_days'] > 0)
        last_seen = df['time_step'].where(observed).groupby(df['patientkey']).ffill()
        dt = (df['time_step'] - last_seen).fillna(df['time_step'] + 1)
        df[c + F38.DT_SUFFIX] = np.log1p(dt).astype('float32')
    return df


# Cleaning

def apply_cleaning(df, stats, flists):
    """Add derived columns, transform and impute one split."""
    df = df.copy()

    # Computed before any value is changed
    df = add_missingness_indicators(df)
    df = add_time_since_last(df)

    # Pre-transplant values reflect dialysis, not graft function.
    pre = df['obs_end_days'] <= 0
    for c in CFG.PRETX_FFILL_BLOCK:
        if c in df.columns:
            df.loc[pre, c] = np.nan

    # log1p transform
    for c in CFG.LOG_TRANSFORM_FEATURES:
        if c in df.columns:
            df[c] = np.log1p(df[c].clip(lower=0))

    # Longitudinal binary -> 0
    dyn_bin_present = [c for c in flists['dyn_bin'] if c in df.columns]
    if dyn_bin_present:
        df[dyn_bin_present] = df[dyn_bin_present].fillna(0)

    # Static continuous -> training median
    for c in flists['static_cont']:
        if c in df.columns:
            df[c] = df[c].fillna(stats['static_cont_median'].get(c, 0))

    # Static categorical -> training mode, or -1 for CATEGORICAL_USE_MISSING_CODE
    for c in flists['static_cat']:
        if c in df.columns:
            df[c] = df[c].fillna(stats['static_cat_mode'].get(c, CFG.STATIC_MISSING_CODE))

    # Longitudinal continuous -> last earlier value, else training mean
    df = impute_dynamic_continuous(df, flists, stats['dynamic_cont_mean'])

    return df


# Column order

def reorder_columns(df):
    """Return the columns in the order of features_v38.column_order(), identical for all splits.

    GenerativeGRU.compute_step_mse requires continuous longitudinal predictors before binary ones.
    """
    want = F38.column_order()
    missing = [c for c in want if c not in df.columns]
    extra = [c for c in df.columns if c not in want]
    if missing:
        raise KeyError(f"Expected output columns are missing after cleaning: {missing}")
    if extra:
        print(f"    Dropping {len(extra)} column(s) not in the 'all' feature set: {extra}")
    return df[want].copy()


# One split

def process_file(filename, stage, flists, imputation_stats=None):
    """Preprocess one split and return the imputation statistics."""
    print(f"\n  === {stage.upper()} ===")
    path = os.path.join(CFG.BASE_PATH, filename)
    df = load_table(path)
    print(f"    Loaded {filename}: {df.shape}")

    hit = EXCLUDE_PATIENTS & set(df['patientkey'].unique())
    if hit:
        n0 = len(df)
        df = df[~df['patientkey'].isin(EXCLUDE_PATIENTS)].reset_index(drop=True)
        print(f"    Excluded {len(hit)} patient(s) {sorted(hit)}: {n0 - len(df)} rows dropped")

    if getattr(CFG, 'MAX_FOLLOWUP_YEARS', None) is not None:
        max_days = CFG.MAX_FOLLOWUP_YEARS * 360
        n0 = len(df)
        df = df[df['obs_end_days'] <= max_days].reset_index(drop=True)
        print(f"    Follow-up capped at {CFG.MAX_FOLLOWUP_YEARS}y "
              f"(obs_end_days <= {max_days}): {n0 - len(df)} rows dropped")

    steps = sorted(df['time_step'].unique())[:5]
    kind = 'days' if (len(steps) > 1 and steps[1] >= 30) else 'index'
    print(f"    time_step encoding: {kind}  (first values: {steps})")

    # Missing-value code -> NaN
    n_sentinel = int((df.select_dtypes(include=[np.number]) == CFG.RAW_MISSING_SENTINEL).sum().sum())
    if n_sentinel:
        df = df.replace(CFG.RAW_MISSING_SENTINEL, np.nan)
        print(f"    Replaced {n_sentinel} occurrences of {CFG.RAW_MISSING_SENTINEL} with NaN")

    # Static predictors recorded per window -> patient's earliest value
    df = df.sort_values(['patientkey', 'time_step']).reset_index(drop=True)
    for c in CFG.STABILIZE_STATIC_FEATURES:
        if c in df.columns:
            n_vary = int(df.groupby('patientkey')[c].nunique().gt(1).sum())
            df[c] = df.groupby('patientkey')[c].transform('first')
            if n_vary:
                print(f"    Stabilized '{c}': {n_vary} varying patient(s) -> earliest value")

    # Remove FEATURES_TO_DROP
    to_drop = [c for c in CFG.FEATURES_TO_DROP if c in df.columns]
    if to_drop:
        df = df.drop(columns=to_drop)
        print(f"    Dropped: {to_drop}")

    # Stop if a configured raw column is missing
    missing = [c for c in all_features(flists) if c not in df.columns]
    if missing:
        raise KeyError(f"Configured raw features absent from {filename}: {missing}")
    if stage == 'train':
        unused = [c for c in df.columns
                  if not c.startswith('label_')
                  and c not in set(all_features(flists)) | set(flists['meta'])]
        print(f"    Raw columns used by no feature list ({len(unused)}): {unused}")

    # Column selection
    final_cols = [c for c in (flists['meta'] + all_features(flists)) if c in df.columns]
    df = df[final_cols].copy()

    # Implausible values -> NaN
    print("    Enforcing plausible ranges...")
    df = enforce_plausible_range(df)

    # Pre-transplant creatinine as a static predictor
    df = add_pretx_statics(df)

    # Ordinal static predictors: -1 -> NaN and flag, before the medians are computed
    df = fix_ordinal_statics(df)

    # The derived static columns are imputed like the other static predictors.
    flists = dict(flists)
    flists['static_cont'] = list(flists['static_cont']) + list(F38.V38_PRETX_STATIC)
    flists['static_cat'] = list(flists['static_cat']) + list(F38.V38_ORDINAL_MISS)

    # Statistics from the training set, reused for validation and test
    if imputation_stats is None:
        print("    Preparing training data for stats...")
        df_for_stats = df.copy()
        pre = df_for_stats['obs_end_days'] <= 0
        for c in CFG.PRETX_FFILL_BLOCK:
            if c in df_for_stats.columns:
                df_for_stats.loc[pre, c] = np.nan

        for c in CFG.LOG_TRANSFORM_FEATURES:
            if c in df_for_stats.columns:
                df_for_stats[c] = np.log1p(df_for_stats[c].clip(lower=0))
        print("    Computing imputation statistics...")
        imputation_stats = compute_imputation_stats(df_for_stats, flists)
        del df_for_stats

    else:
        print("    Reusing training statistics...")

    # Cleaning
    df = apply_cleaning(df, imputation_stats, flists)

    # Column order
    df = reorder_columns(df)

    # Summary
    monitored = [c for c in df.columns if c.endswith(F38.MONITORED_SUFFIX)]
    if monitored:
        rates = {c: 100.0 * df[c].mean() for c in monitored}
        lo = min(rates.values())
        hi = max(rates.values())
        print(f"    {len(monitored)} _monitored indicators: {lo:.1f}%-{hi:.1f}% measured")
    dt_cols = [c for c in df.columns if c.endswith(F38.DT_SUFFIX)]
    if dt_cols:
        print(f"    {len(dt_cols)} _dt channels: mean log1p(windows since last) = "
              f"{df[dt_cols].values.mean():.2f}")

    n_nan = int(df.isna().sum().sum())
    print(f"    NaN check: {n_nan}")
    if n_nan > 0:
        print(f"    WARNING: {n_nan} unexpected NaN!")
        for col in df.columns:
            n = int(df[col].isna().sum())
            if n > 0:
                print(f"      {col}: {n}")

    # Write
    write_table(df, cleaned_path(CFG, stage), CFG,
                label=f"{df.shape[1]} columns")

    if CFG.WRITE_POSTONLY:
        df_post = df[df['obs_end_days'] > 0].copy()
        n_lost = df['patientkey'].nunique() - df_post['patientkey'].nunique()
        note = f"{df_post['patientkey'].nunique()} patients"
        if n_lost:
            note += f", {n_lost} patient(s) had only a pre-transplant row"
        write_table(df_post, postonly_path(CFG, stage), CFG, label=note)

    return imputation_stats


# Main

def main():
    """Preprocess the training, validation and test splits."""
    os.makedirs(CFG.OUTPUT_DIR, exist_ok=True)

    print("=" * 70)
    print(f"  PREPROCESS — {CFG.FEATURES_VERSION}")
    print("=" * 70)
    print(f"  Base path:    {CFG.BASE_PATH}")
    print(f"  Output path:  {CFG.OUTPUT_DIR}")
    print(f"\n  Stage-1 decisions:")
    print(f"    FEATURES_TO_DROP:            {CFG.FEATURES_TO_DROP}")
    print(f"    ORDINAL_STATIC_FEATURES:     {len(CFG.ORDINAL_STATIC_FEATURES)} (-1 -> NaN + flag)")
    print(f"    PRETX_STATIC_SOURCES:        {len(CFG.PRETX_STATIC_SOURCES)}")
    print(f"    LOG_TRANSFORM_FEATURES:      {CFG.LOG_TRANSFORM_FEATURES}")
    print(f"    ADD_MISSINGNESS_INDICATOR:   {len(CFG.ADD_MISSINGNESS_INDICATOR)}")
    print(f"    ADD_TIME_SINCE_LAST:         {len(CFG.ADD_TIME_SINCE_LAST)}")
    print(f"    STABILIZE_STATIC_FEATURES:   {CFG.STABILIZE_STATIC_FEATURES}")
    print(f"    PLAUSIBLE_RANGES_DYNAMIC:    {len(CFG.PLAUSIBLE_RANGES_DYNAMIC)} features (clip)")
    print(f"    PLAUSIBLE_RANGES_STATIC:     {len(CFG.PLAUSIBLE_RANGES_STATIC)} features (clip)")

    # Raw columns; FEATURES_CONFIG['v3.8']['all'] describes the output files.
    flists = F38.raw_feature_lists()
    drop = set(CFG.FEATURES_TO_DROP)
    for k in ('static_cat', 'static_cont', 'dyn_bin', 'dyn_cont'):
        flists[k] = [c for c in flists[k] if c not in drop]

    train_stats = process_file(CFG.RAW_FILES['train'],      'train',      flists)
    process_file(CFG.RAW_FILES['validation'], 'validation', flists, train_stats)
    process_file(CFG.RAW_FILES['test'],       'test',       flists, train_stats)

    print("\n" + "=" * 70)
    print(f"  DONE — cleaned data in: {CFG.OUTPUT_DIR}")
    print(f"  Train on the *_{CFG.CLEANED_SUFFIX} files (.csv and .parquet).")
    print(f"  Next: 03_run_diagnostics_cleaned.py, then 04_run_validation.py")
    print("=" * 70)


if __name__ == '__main__':
    main()