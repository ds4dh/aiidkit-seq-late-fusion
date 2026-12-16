"""Helpers for the steps that run saved models; used with the fusion and fusion_pathogens modules.

Predictors that HCFMB does not collect keep the values given by the STCS cleaning rules (steps 04 and 06);
for the published models, predictions are averaged over the six Swiss transplant centers.
"""

import numpy as np
import torch

N_CENTERS = 6
BATCH = 256


def select(d, keys):
    """Keep the patients in `keys` (None = all); d = (Xs, Xd, Y, pks, tss), first axis = patient."""
    Xs, Xd, Y, pks, tss = d
    if keys is None:
        return d
    idx = [i for i, p in enumerate(pks) if p[0] in keys]
    assert len(idx) == len(keys), f'{len(keys) - len(idx)} selected patients not found in the data'
    return Xs[idx], Xd[idx], Y[idx], [pks[i] for i in idx], [tss[i] for i in idx]


@torch.no_grad()
def ensemble_probs(models, Xd, Xs):
    """Mean predicted probability of the models, per patient and month."""
    out = np.zeros(Xd.shape[:2], dtype=np.float64)
    for m in models:
        for i in range(0, Xd.shape[0], BATCH):
            out[i:i + BATCH] += torch.sigmoid(m(Xd[i:i + BATCH], Xs[i:i + BATCH])).numpy()
    return out / len(models)


def predict_center_averaged(models, Xd, Xs, center_idx, cat_scaler):
    """Mean probability over the six Swiss center codes (the center is unknown for HCFMB)."""
    p = 0
    for code in range(N_CENTERS):
        Xc = Xs.clone()
        Xc[:, center_idx] = code * cat_scaler.scale_[center_idx] + cat_scaler.min_[center_idx]
        p = p + ensemble_probs(models, Xd, Xc)
    return p / N_CENTERS


def flatten(P, Y, pks, tss):
    """Labelled patient-months only (label 0/1)."""
    import pandas as pd
    Y = Y.numpy()
    valid = (Y == 0) | (Y == 1)
    return pd.DataFrame({'patientkey': np.asarray(pks, dtype=object)[valid],
                         'time_step': np.asarray(tss)[valid].astype(int),
                         'y_true': Y[valid].astype(int), 'p_raw': P[valid]})