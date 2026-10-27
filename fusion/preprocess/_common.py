"""Shared helpers of the preprocessing scripts: feature lists, file input and output, printing.
"""

import os
import pandas as pd


def per_patient_static(df):
    """Return the earliest row of each patient, for summarizing static predictors."""
    if 'time_step' in df.columns:
        df = df.sort_values(['patientkey', 'time_step'])
    return df.drop_duplicates(subset='patientkey', keep='first')


def resolve_features(cfg, features_config, feature_key):
    """Return the column lists of a feature set, without FEATURES_TO_DROP."""
    feats = features_config[cfg.FEATURES_VERSION][feature_key]
    drop = set(cfg.FEATURES_TO_DROP)
    return {
        'meta':        list(feats['meta_cols']),
        'static_cat':  [c for c in feats['static_cat']     if c not in drop],
        'static_cont': [c for c in feats['static_cont']    if c not in drop],
        'dyn_bin':     [c for c in feats['dynamic_binary'] if c not in drop],
        'dyn_cont':    [c for c in feats['dynamic_cont']   if c not in drop],
    }


def all_features(flists):
    """Return all predictor names of a feature-list dictionary."""
    return flists['static_cat'] + flists['static_cont'] + flists['dyn_bin'] + flists['dyn_cont']


def section(title):
    """Print a section header."""
    print(f"\n{'=' * 70}\n  {title}\n{'=' * 70}")


def subsection(title):
    """Print a subsection header."""
    print(f"\n  ── {title} " + "─" * max(0, 60 - len(title)))


def load_table(path, dtypes=None):
    """Load a parquet or CSV file; pass dtypes=features_v37.load_dtypes() for CSV."""
    if str(path).endswith('.parquet'):
        return pd.read_parquet(path)
    return pd.read_csv(path, dtype=dtypes)


def write_table(df, parquet_path, cfg, label=''):
    """Write a split as parquet, and as CSV if cfg.ALSO_WRITE_CSV is True."""
    df.to_parquet(parquet_path, index=False)
    size = os.path.getsize(parquet_path) / 1e6
    suffix = f", {label}" if label else ""
    print(f"    Saved: {parquet_path}   ({len(df)} rows{suffix}, {size:.1f} MB)")

    if getattr(cfg, 'ALSO_WRITE_CSV', False):
        csv_path = str(parquet_path).replace('.parquet', '.csv')
        df.to_csv(csv_path, index=False, encoding='utf-8')
        size = os.path.getsize(csv_path) / 1e6
        print(f"    Saved: {csv_path}   ({size:.1f} MB)")


def load_raw_splits(cfg):
    """Return the raw splits that exist, as {stage: DataFrame}."""
    out = {}
    for stage, fname in cfg.RAW_FILES.items():
        path = os.path.join(cfg.BASE_PATH, fname)
        if os.path.exists(path):
            out[stage] = load_table(path)
    return out


def cleaned_path(cfg, stage):
    """Return the path of the preprocessed file with all rows."""
    return os.path.join(cfg.OUTPUT_DIR, f"{stage}_{cfg.CLEANED_SUFFIX}.parquet")


def postonly_path(cfg, stage):
    """Return the path of the preprocessed file without the pre-transplant row."""
    return os.path.join(cfg.OUTPUT_DIR, f"{stage}_{cfg.POSTONLY_SUFFIX}.parquet")