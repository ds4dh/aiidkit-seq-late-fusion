"""Loading of the preprocessed files as sequences (recurrent models) or rows (tree-based models)."""

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler, MinMaxScaler

from fusion_config import (
    PATIENT_KEY, TIME_STEP, TARGET_COL,
    STATIC_CAT, STATIC_CONT, DYNAMIC_CONT, STATIC_FEATURES, DYNAMIC_FEATURES,
)
from config.features_v38 import dtype_map


def load_sequences(csv_path, scaler=None, max_len=None, target_col=TARGET_COL):
    """Load a split and build one padded sequence per patient.

    The scalers are fitted when scaler is None (training set) and reused otherwise.

    Returns:
        X_static     : (N, S) baseline predictors
        X_dyn        : (N, T, D) longitudinal predictors, padded to max_len
        Y            : (N, T) labels, padded with -1
        lengths      : (N,) sequence lengths without padding
        scaler       : (StandardScaler, MinMaxScaler) for continuous and categorical predictors
        static_feat  : baseline predictor names
        dynamic_feat : longitudinal predictor names
        patientkeys  : (N, max_len) patient key per time step
        time_steps   : (N, max_len) time step, padded with -999
    """
    print(f"  Loading sequences from {csv_path} ...")
    df = pd.read_csv(csv_path, dtype=dtype_map())

    df = df.sort_values([PATIENT_KEY, TIME_STEP]).reset_index(drop=True)

    if max_len is None:
        max_len = int(df.groupby(PATIENT_KEY).size().max())

    # Scalers are fitted on the training set only.
    cont_cols = [c for c in STATIC_CONT + DYNAMIC_CONT if c in df.columns]
    cat_cols = [c for c in STATIC_CAT if c in df.columns]

    if scaler is None:
        scaler = (StandardScaler().fit(df[cont_cols]), MinMaxScaler().fit(df[cat_cols]))

    df[cont_cols] = scaler[0].transform(df[cont_cols])
    df[cat_cols] = scaler[1].transform(df[cat_cols])

    static_feat  = [f for f in STATIC_FEATURES  if f in df.columns]
    dynamic_feat = [f for f in DYNAMIC_FEATURES if f in df.columns]
    grouped = df.groupby(PATIENT_KEY, sort=False)

    X_static_list, X_dyn_list, Y_list, lengths = [], [], [], []
    patientkeys, time_steps = [], []

    for patient_id, group in grouped:
        s_data  = group[static_feat].values[0]
        d_data  = group[dynamic_feat].values
        y_data  = group[target_col].values
        ts_data = group[TIME_STEP].values

        seq_len = len(d_data)
        lengths.append(min(seq_len, max_len))

        if seq_len > max_len:
            d_data    = d_data[:max_len]
            y_data    = y_data[:max_len]
            ts_padded = list(ts_data[:max_len])
        else:
            pad = max_len - seq_len
            d_data    = np.pad(d_data, ((0, pad), (0, 0)), mode='constant')
            y_data    = np.pad(y_data, (0, pad), constant_values=-1)
            ts_padded = list(ts_data) + [-999] * pad

        X_static_list.append(s_data)
        X_dyn_list.append(d_data)
        Y_list.append(y_data)
        patientkeys.append([patient_id] * max_len)
        time_steps.append(ts_padded)

    return (torch.tensor(np.array(X_static_list), dtype=torch.float32),
            torch.tensor(np.array(X_dyn_list),    dtype=torch.float32),
            torch.tensor(np.array(Y_list),        dtype=torch.float32),
            torch.tensor(lengths,                 dtype=torch.long),
            scaler, static_feat, dynamic_feat,
            patientkeys, time_steps)


def load_flat(csv_path, scaler=None, target_col=TARGET_COL):
    """Load a split with one row per patient-month, for the tree-based models.

    Rows without a 0/1 label are removed after scaling.

    Returns:
        df          : DataFrame with scaled predictors
        scaler      : (StandardScaler, MinMaxScaler) for continuous and categorical predictors
        patientkeys : patient key per row
        time_steps  : time step per row
    """
    print(f"  Loading {csv_path} ...")
    df = pd.read_csv(csv_path, dtype=dtype_map())

    df = df.sort_values([PATIENT_KEY, TIME_STEP]).reset_index(drop=True)

    cont_cols = [c for c in STATIC_CONT + DYNAMIC_CONT if c in df.columns]
    cat_cols = [c for c in STATIC_CAT if c in df.columns]

    if scaler is None:
        scaler = (StandardScaler().fit(df[cont_cols]), MinMaxScaler().fit(df[cat_cols]))

    df[cont_cols] = scaler[0].transform(df[cont_cols])
    df[cat_cols] = scaler[1].transform(df[cat_cols])

    df = df[df[target_col].isin([0, 1])].copy()

    patientkeys = df[PATIENT_KEY].tolist()
    time_steps  = df[TIME_STEP].tolist()

    return df, scaler, patientkeys, time_steps