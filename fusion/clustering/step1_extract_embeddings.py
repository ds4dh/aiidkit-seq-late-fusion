"""Step 1: extract the embeddings of every valid patient-month (label 0 or 1) in each split.

The embedding is dyn_head: the 64 values the longitudinal pathway
computes from the GRU hidden state before its output layer.
Output: OUT_HIDDEN/{split}_{embedding}.parquet with patientkey, time_step, split, label and the embedding.
"""

import os
import sys

# fusion/ and the repository root must be importable.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, '..'))
sys.path.insert(0, os.path.join(_HERE, '..', '..'))

import json

import numpy as np
import pandas as pd
import torch

from exp_config import (
    MODEL_PT, MODEL_JSON, HIDDEN_SIZE, SEED, OUT_HIDDEN,
)
from fusion.fusion_config import (
    TRAIN_CSV, VAL_CSV, TEST_CSV, PATIENT_KEY, TIME_STEP,
)
from fusion.data import load_sequences
from fusion.models import LateGated
from fusion.train import set_seed


# Settings
EMBEDDINGS = ['dyn_head']

SPLITS = ['train', 'val', 'test']
BATCH_SIZE = 256


def load_classifier(meta_path, weights_path, device):
    """Load the Late-Gated model and its metadata."""
    with open(meta_path) as f:
        meta = json.load(f)
    model = LateGated(
        dynamic_size=meta['n_dynamic'],
        static_size=meta['n_static'],
        hidden_size=meta['hidden_size'],
        arch=meta['arch'],
    )
    model.load_state_dict(torch.load(weights_path, map_location=device,
                                     weights_only=True))
    model.to(device).eval()
    return model, meta


def valid_index(lengths, labels):
    """Return the row and time-step positions and labels of every patient-month with a 0/1 label."""
    T = labels.shape[1]
    y = labels.numpy()
    within = np.arange(T)[None, :] < lengths.numpy()[:, None]
    ok = np.isin(y, (0.0, 1.0)) & within
    rows, ts = np.nonzero(ok)
    return rows, ts, y[rows, ts].astype(np.int8)


@torch.no_grad()
def supervised_blocks(model, X_dyn, X_stat, device, wanted):
    """Return {'dyn_head': (N, T, 64)}: the hidden layer of the longitudinal pathway."""
    out = {'dyn_head': []}
    for start in range(0, X_dyn.shape[0], BATCH_SIZE):
        xd = X_dyn[start:start + BATCH_SIZE].to(device)
        h, _ = model.rnn(xd)
        # Dropout is inactive in eval mode, so these equal the values of forward().
        out['dyn_head'].append(model.head_dyn[:3](h).cpu().numpy())
    return {k: np.concatenate(v, 0) for k, v in out.items()}


def to_frame(block, name, rows, ts, lab, pk, split_name):
    """Return one row per valid patient-month with its embedding."""
    vals = block[rows, ts, :]
    meta = pd.DataFrame({
        PATIENT_KEY: [pk[r][t] for r, t in zip(rows, ts)],
        TIME_STEP: ts.astype(np.int32),
        'split': split_name,
        'label': lab,
    })
    cols = [f'{name}_{d}' for d in range(vals.shape[1])]
    return pd.concat([meta, pd.DataFrame(vals, columns=cols)], axis=1)


def main():
    """Extract and save the embeddings of all splits."""
    set_seed(SEED)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Device: {device}")
    os.makedirs(OUT_HIDDEN, exist_ok=True)

    print("Loading classifier...")
    model, meta = load_classifier(MODEL_JSON, MODEL_PT, device)
    print(f"  {meta['model_class']}, arch={meta['arch']}, h={meta['hidden_size']}, "
          f"n_dyn={meta['n_dynamic']}, n_stat={meta['n_static']}, "
          f"use_llr={meta.get('use_llr')}")
    assert meta['hidden_size'] == HIDDEN_SIZE, (
        f"HIDDEN_SIZE={HIDDEN_SIZE} but model hidden_size={meta['hidden_size']}")
    assert not meta.get('use_llr', False), (
        "Checkpoint was trained WITH the LLR channel, but this script loads the "
        "no-LLR sequences. Point MODEL_PT at the no-LLR model.")

    print("Loading data (no LLR)...")
    Xs_tr, Xd_tr, Y_tr, len_tr, scaler, _, _, pk_tr, ts_tr = load_sequences(TRAIN_CSV)
    T = Xd_tr.shape[1]
    Xs_val, Xd_val, Y_val, len_val, _, _, _, pk_val, _ = load_sequences(
        VAL_CSV, scaler=scaler, max_len=T)
    Xs_te, Xd_te, Y_te, len_te, _, _, _, pk_te, _ = load_sequences(
        TEST_CSV, scaler=scaler, max_len=T)

    assert Xd_tr.shape[-1] == meta['n_dynamic'], (
        f"Dynamic dim mismatch: data has {Xd_tr.shape[-1]}, model expects "
        f"{meta['n_dynamic']}.")

    splits = {
        'train': (Xd_tr, Xs_tr, len_tr, pk_tr, Y_tr),
        'val':   (Xd_val, Xs_val, len_val, pk_val, Y_val),
        'test':  (Xd_te, Xs_te, len_te, pk_te, Y_te),
    }

    for split_name in SPLITS:
        xd, xs, lengths, pk, y = splits[split_name]
        rows, ts, lab = valid_index(lengths, y)
        print(f"\n{split_name}: {len(rows)} valid patient-months, "
              f"{int((lab == 1).sum())} positive "
              f"({100 * (lab == 1).mean():.2f}%)")

        blocks = supervised_blocks(model, xd, xs, device, set(EMBEDDINGS))

        for name in EMBEDDINGS:
            df = to_frame(blocks[name], name, rows, ts, lab, pk, split_name)
            path = os.path.join(OUT_HIDDEN, f'{split_name}_{name}.parquet')
            df.to_parquet(path, index=False)
            print(f"  {name:<16} {len(df):>7} x {df.shape[1] - 4:>3} dims "
                  f"({df[PATIENT_KEY].nunique()} patients) -> {path}")

    print("\nDone.")


if __name__ == '__main__':
    main()