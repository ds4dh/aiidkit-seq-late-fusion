"""Patient and infection metadata for the subgroup analyses (stratified_bootstrap_stats.py).

patient_metadata.csv: one row per patient with the static predictors of the preprocessed files.
Categorical codes are also decoded with categorical_mappings.json, in <column>__decoded.

infection_episodes.csv: one row per positive patient-month.
Each row is matched to the clinically significant bacterial infections of the TEAV records
that began in the outcome window (obs_end_days, obs_end_days + 30].
If several infections began in the window, the earliest provides the pathogen, site and type.

Usage: python create_patient_metadata.py
"""

import json
import os

import numpy as np
import pandas as pd
import pyarrow as pa

from config.features_config import FEATURES_CONFIG


# Paths and settings
ARROW_PATHS = [
    "aiidkit/mounted/processed/v3.6/teav/random_split/fup_None/train/data-00000-of-00001.arrow",
    "aiidkit/mounted/processed/v3.6/teav/random_split/fup_None/validation/data-00000-of-00001.arrow",
    "aiidkit/mounted/processed/v3.6/teav/random_split/fup_None/test/data-00000-of-00001.arrow",
]

TABULAR_PATHS = [
    "local/v3.7/time_step_030d/processed_cleaned/train_cleaned.csv",
    "local/v3.7/time_step_030d/processed_cleaned/validation_cleaned.csv",
    "local/v3.7/time_step_030d/processed_cleaned/test_cleaned.csv",
]

MAPPINGS_PATH = "local/v3.7/time_step_030d/categorical_mappings.json"

OUTPUT_DIR = "create_metadata"

DATASET_VERSION = 'v3.7'
SELECTED_FEATURE_CONFIG = 'selected'

STATIC_CAT = list(FEATURES_CONFIG[DATASET_VERSION][SELECTED_FEATURE_CONFIG]['static_cat'])
STATIC_CONT = list(FEATURES_CONFIG[DATASET_VERSION][SELECTED_FEATURE_CONFIG]['static_cont'])

LABEL_COL = 'label_infection_bacteria_0030d'
WINDOW_DAYS = 30


# Input helpers

def read_arrow(path):
    """Read an Arrow file in stream or file format."""
    for reader_fn in [
        lambda p: pa.ipc.open_stream(open(p, 'rb')).read_all(),
        lambda p: pa.ipc.open_file(p).read_all(),
    ]:
        try:
            return reader_fn(path).to_pandas()
        except Exception:
            continue
    raise RuntimeError(f"Could not read {path}")


def explode_teav(df):
    """Return one row per (patientid, time_days, entity, attribute, value)."""
    rows = []
    for _, row in df.iterrows():
        pid = row['patientid']
        for t, e, a, v in zip(row['time'], row['entity'],
                              row['attribute'], row['value']):
            rows.append({
                'patientid': pid, 'time_days': t,
                'entity': e, 'attribute': a, 'value': v,
            })
    return pd.DataFrame(rows)


def decode_categorical(series, mapping):
    """Decode integer codes with a {code: label} mapping; -1 and NaN become 'Missing'."""
    def _decode(val):
        if pd.isna(val) or val == -1:
            return 'Missing'
        try:
            key = str(int(val))
        except (ValueError, TypeError):
            return f'Unknown({val})'
        return mapping.get(key, f'Unknown({val})')
    return series.apply(_decode)


# Loading

def load_tabular():
    """Load the three preprocessed splits with a split column."""
    print("=" * 70)
    print("  PART A1: Loading tabular CSVs")
    print("=" * 70)
    dfs = []
    for p, split in zip(TABULAR_PATHS, ['train', 'validation', 'test']):
        print(f"  Reading ({split}): {p}")
        df = pd.read_csv(p)
        df['split'] = split
        dfs.append(df)
    tab = pd.concat(dfs, ignore_index=True)
    tab['patientid'] = tab['patientid'].astype(str)
    print(f"  Tabular shape: {tab.shape}")
    print(f"  Unique patients:    {tab['patientid'].nunique()}")
    print(f"  Unique patientkeys: {tab['patientkey'].nunique()}")
    return tab


def load_teav_bacterial_episodes():
    """Return one row per clinically significant bacterial infection in the TEAV records."""
    print(f"\n{'=' * 70}")
    print("  PART A2: Loading TEAV (clinically significant bacterial events)")
    print("=" * 70)
    teav_dfs = []
    for p in ARROW_PATHS:
        print(f"  Reading TEAV: {p}")
        raw = read_arrow(p)
        teav_dfs.append(explode_teav(raw))
    teav = pd.concat(teav_dfs, ignore_index=True).drop_duplicates()
    teav['patientid'] = teav['patientid'].astype(str)

    inf = teav[teav['entity'] == 'Infection'].copy()
    inf_wide = inf.pivot_table(
        index=['patientid', 'time_days'],
        columns='attribute',
        values='value',
        aggfunc='first',
    ).reset_index()

    # Clinically significant bacterial infections only
    bact = inf_wide[
        (inf_wide.get('Clinically significant') == 'True') &
        (inf_wide.get('Category') == 'Bacteria')
    ].copy()

    print(f"  Total Infection events (wide):                {len(inf_wide):,}")
    print(f"  Clinically significant bacterial events:      {len(bact):,}")
    print(f"  Available attribute columns: "
          f"{[c for c in bact.columns if c not in ('patientid', 'time_days')]}")
    return bact


# infection_episodes.csv

def build_episodes(tab, bacteria):
    """Match each positive patient-month to the infections that began in its outcome window.

    The earliest infection provides the main fields; all pathogens and sites are listed in all_pathogens and all_sites.
    """
    print(f"\n{'=' * 70}")
    print("  PART B: Building infection_episodes.csv")
    print(f"  Match window: (obs_end, obs_end + {WINDOW_DAYS}] (forward)")
    print("=" * 70)

    pos = tab[tab[LABEL_COL] == 1][
        ['patientkey', 'patientid', 'time_step', 'obs_end_days', 'split']
    ].copy()
    print(f"  label==1 rows in CSV: {len(pos):,}")

    # Column names
    rename = {
        'Category':              'category',
        'Pathogen':              'pathogen',
        'Site':                  'infection_site',
        'Type':                  'infection_type',
        'Resistance - MDR':      'resistance_mdr',
        'Resistance - ESBL':     'resistance_esbl',
        'Resistance - CPE':      'resistance_cpe',
        'Resistance - PENR':     'resistance_penr',
        'Resistance - VRE':      'resistance_vre',
    }
    bact = bacteria.rename(columns=rename)

    bact_by_pid = {pid: g.sort_values('time_days')
                   for pid, g in bact.groupby('patientid')}

    teav_attr_cols = [v for v in rename.values() if v in bact.columns]

    rows = []
    for _, r in pos.iterrows():
        pid = str(r['patientid'])
        obs_end = r['obs_end_days']

        base = {
            'patientkey':    r['patientkey'],
            'patientid':     pid,
            'time_step':     int(r['time_step']),
            'obs_end_days':  obs_end,
            'split':         r['split'],
        }

        pat_bac = bact_by_pid.get(pid, None)
        in_window = None
        if pat_bac is not None and not pd.isna(obs_end):
            mask = ((pat_bac['time_days'] > obs_end) &
                    (pat_bac['time_days'] <= obs_end + WINDOW_DAYS))
            in_window = pat_bac[mask]
            if len(in_window) == 0:
                in_window = None

        if in_window is None:
            # No matching infection
            base.update({col: np.nan for col in teav_attr_cols})
            base.update({
                'n_events_in_window':  0,
                'all_pathogens':       np.nan,
                'all_sites':           np.nan,
                'matched_to_teav':     0,
                'teav_event_time':     np.nan,
            })
            rows.append(base)
            continue

        # The earliest infection in the window provides the main fields.
        first = in_window.iloc[0]
        for col in teav_attr_cols:
            base[col] = first.get(col, np.nan)
        base['teav_event_time'] = first['time_days']

        all_pathogens = in_window['pathogen'].dropna().tolist() \
            if 'pathogen' in in_window.columns else []
        all_sites = in_window['infection_site'].dropna().tolist() \
            if 'infection_site' in in_window.columns else []
        base.update({
            'n_events_in_window':  len(in_window),
            'all_pathogens':       ';'.join(all_pathogens) if all_pathogens else np.nan,
            'all_sites':           ';'.join(all_sites) if all_sites else np.nan,
            'matched_to_teav':     1,
        })
        rows.append(base)

    eps = pd.DataFrame(rows)

    out = os.path.join(OUTPUT_DIR, 'infection_episodes.csv')
    eps.to_csv(out, index=False)

    n_matched = int(eps['matched_to_teav'].sum())
    n_multi = int((eps['n_events_in_window'] > 1).sum())
    print(f"\n  Saved: {out}")
    print(f"  Shape: {eps.shape}")
    print(f"  Matched to TEAV: {n_matched}/{len(eps)} "
          f"({100 * n_matched / len(eps):.1f}%)")
    print(f"  Multi-event windows (n_events_in_window > 1): {n_multi}")

    print(f"\n  Pathogen distribution (matched only, top 15):")
    if 'pathogen' in eps.columns:
        for p, c in eps['pathogen'].value_counts(dropna=False).head(15).items():
            print(f"    {str(p):30s} {c}")
    print(f"\n  Site distribution (matched only, top 15):")
    if 'infection_site' in eps.columns:
        for s, c in eps['infection_site'].value_counts(dropna=False).head(15).items():
            print(f"    {str(s):30s} {c}")

    return eps


# patient_metadata.csv

def build_patient_metadata(tab, cat_mappings):
    """Return one row per patient with the static predictors and decoded categories."""
    print(f"\n{'=' * 70}")
    print("  PART C: Building patient_metadata.csv")
    print("=" * 70)

    # Static predictors are constant within a patient; the earliest row is used.
    meta = (tab.sort_values(['patientid', 'time_step'])
              .groupby('patientid', as_index=False)
              .first())

    keep = ['patientkey', 'patientid', 'split']
    keep += [c for c in STATIC_CAT if c in meta.columns]
    keep += [c for c in STATIC_CONT if c in meta.columns]
    meta = meta[keep].copy()

    # Decoded categories are added as <column>__decoded; the codes are kept.
    print(f"\n  Decoding categorical features (where mapping exists)...")
    n_decoded = 0
    for col in STATIC_CAT:
        if col in meta.columns and col in cat_mappings:
            decoded_col = f'{col}__decoded'
            meta[decoded_col] = decode_categorical(meta[col], cat_mappings[col])
            n_missing = (meta[decoded_col] == 'Missing').sum()
            n_unknown = meta[decoded_col].astype(str).str.startswith('Unknown').sum()
            print(f"    {col:50s}  missing={n_missing:>4}, unknown={n_unknown}")
            n_decoded += 1
    print(f"  Decoded {n_decoded} categorical columns.")
    print(f"  ({len(STATIC_CAT) - n_decoded} categoricals have no mapping "
          f"and remain as raw integers.)")

    out = os.path.join(OUTPUT_DIR, 'patient_metadata.csv')
    meta.to_csv(out, index=False)
    print(f"\n  Saved: {out}")
    print(f"  Shape: {meta.shape}")
    print(f"  Patients per split:")
    for s, c in meta['split'].value_counts().items():
        print(f"    {s:15s} {c}")

    return meta


# Main

def main():
    """Build and save both files."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    with open(MAPPINGS_PATH, 'r') as f:
        cat_mappings = json.load(f)
    print(f"Loaded categorical mappings: {len(cat_mappings)} features")

    tab = load_tabular()
    bacteria = load_teav_bacterial_episodes()

    eps = build_episodes(tab, bacteria)
    meta = build_patient_metadata(tab, cat_mappings)

    print(f"\n{'=' * 70}")
    print("  DONE")
    print(f"{'=' * 70}")
    print(f"  patient_metadata.csv     : {meta.shape[0]} patients × {meta.shape[1]} cols")
    print(f"  infection_episodes.csv   : {eps.shape[0]} episodes × {eps.shape[1]} cols")
    print()


if __name__ == '__main__':
    main()