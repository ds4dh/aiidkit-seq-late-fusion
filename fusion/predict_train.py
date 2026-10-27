"""Predictions of the seed-42 Late-Gated model on the training set, used by the clustering analysis.

These in-sample predictions describe the risk of each cluster; they are not a performance estimate.
The script first reproduces the saved test predictions to confirm that the same model and preprocessing are used.
The output also contains the logits of both pathways and the gate weight.
It is written to predictions_train/, outside predictions/, so that evaluate.py does not read it.

Usage: python predict_train.py
"""

import os
import sys
import json

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)  # fusion/
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, '..')))  # repository root

import numpy as np
import pandas as pd
import torch

from fusion_config import TRAIN_CSV, TEST_CSV, PATIENT_KEY, TIME_STEP
from data import load_sequences
from models import LateGated
from train import set_seed

# Settings
SEED        = 42
HIDDEN_SIZE = 64
MODEL_TAG   = 'Late-Gated_h64_seed42'

# Paths relative to this file
MODEL_DIR  = os.path.join(_HERE, 'outputs_final', 'seq_gru', 'saved_models')
MODEL_PT   = os.path.join(MODEL_DIR, f'{MODEL_TAG}.pt')
MODEL_JSON = os.path.join(MODEL_DIR, f'{MODEL_TAG}.json')

PRED_DIR  = os.path.join(_HERE, 'outputs_final', 'seq_gru', 'predictions')
PRED_TEST = os.path.join(PRED_DIR, f'{MODEL_TAG}.csv')  # saved test predictions, used for verification
OUT_DIR   = os.path.join(_HERE, 'outputs_final', 'seq_gru', 'predictions_train')

BATCH = 256

# Check that the model reproduces the saved test predictions
VERIFY_AGAINST_TEST = True
VERIFY_TOL = 1e-5


def load_model(meta_path, weights_path, device):
    """Load the Late-Gated model and its metadata in eval mode."""
    with open(meta_path) as f:
        meta = json.load(f)
    model = LateGated(dynamic_size=meta['n_dynamic'],
                      static_size=meta['n_static'],
                      hidden_size=meta['hidden_size'],
                      arch=meta['arch'])
    model.load_state_dict(torch.load(weights_path, map_location=device,
                                     weights_only=True))
    model.to(device)
    model.eval()  # eval mode disables dropout
    return model, meta


def predict_split(model, X_dyn, X_stat, lengths, patientkeys, time_steps,
                  labels, split_name, device, hidden_size):
    """Return one row per valid patient-month with the probability, the logit, both pathway logits and the gate.

    logit = g * logit_d + (1 - g) * logit_s, as in models.LateGated.
    """
    rows = []
    with torch.no_grad():
        n = X_dyn.shape[0]
        for start in range(0, n, BATCH):
            end = min(start + BATCH, n)
            xd = X_dyn[start:end].to(device)
            xs = X_stat[start:end].to(device)

            h, _ = model.rnn(xd)
            # Dropout is inactive in eval mode, so the logits equal those of forward().
            s = xs.unsqueeze(1).expand(-1, h.size(1), -1)

            logit_d = model.head_dyn(h).squeeze(-1)
            logit_s = model.head_stat(s).squeeze(-1)
            g = model.gate(torch.cat([h, s], dim=-1)).squeeze(-1)
            logit = g * logit_d + (1 - g) * logit_s
            prob = torch.sigmoid(logit)

            ld = logit_d.cpu().numpy(); ls = logit_s.cpu().numpy()
            gg = g.cpu().numpy(); lg = logit.cpu().numpy(); pp = prob.cpu().numpy()

            for i in range(end - start):
                gidx = start + i
                seq_len = lengths[gidx].item()
                for t in range(seq_len):
                    lbl = labels[gidx, t].item()
                    if lbl not in (0.0, 1.0):  # padded (-1) or censored (-100)
                        continue
                    rows.append({
                        PATIENT_KEY: patientkeys[gidx][t],
                        TIME_STEP: int(time_steps[gidx][t]),
                        'y_true': int(lbl),
                        'y_prob': float(pp[i, t]),
                        'logit': float(lg[i, t]),
                        'logit_dyn': float(ld[i, t]),
                        'logit_stat': float(ls[i, t]),
                        'gate': float(gg[i, t]),
                        'split': split_name,
                        'seed': SEED,
                        'hidden_size': hidden_size,
                    })
    return pd.DataFrame(rows)


def verify(model, Xd, Xs, ln, pk, ts, Y, device, meta):
    """Stop if the recomputed test predictions differ from the saved ones."""
    if not os.path.exists(PRED_TEST):
        print(f"  ! no saved test CSV at {PRED_TEST} — skipping verification.")
        return
    ours = predict_split(model, Xd, Xs, ln, pk, ts, Y, 'test', device,
                         meta['hidden_size'])
    saved = pd.read_csv(PRED_TEST)

    if PATIENT_KEY in saved.columns and TIME_STEP in saved.columns:
        m = ours.merge(saved[[PATIENT_KEY, TIME_STEP, 'y_prob']],
                       on=[PATIENT_KEY, TIME_STEP], suffixes=('', '_saved'))
        if len(m) != len(ours):
            print(f"  ! merge lost rows: ours={len(ours)} matched={len(m)}")
        d = float(np.abs(m['y_prob'] - m['y_prob_saved']).max())
    else:
        print("  ! saved test CSV lacks keys; comparing sorted distributions.")
        a = np.sort(ours['y_prob'].values); b = np.sort(saved['y_prob'].values)
        if len(a) != len(b):
            print(f"  ! ROW COUNT MISMATCH: ours={len(a)} saved={len(b)}")
            raise SystemExit(1)
        d = float(np.abs(a - b).max())

    if d < VERIFY_TOL:
        print(f"  VERIFY OK: max |delta y_prob| on test = {d:.2e}  "
              f"(same model, same preprocessing)")
    else:
        print(f"  VERIFY FAILED: max |delta y_prob| = {d:.3e} > {VERIFY_TOL:g}")
        print("    STOP — the train predictions would not correspond to the model")
        print("    that produced the paper's test numbers. Likely causes:")
        print("      - MODEL_PT points at a different checkpoint than PRED_TEST")
        print("      - the feature scaler is not being fit on TRAIN and reused")
        print("      - the checkpoint came from a run with a different feature set")
        raise SystemExit(1)


def main():
    """Verify the model and save the training predictions."""
    set_seed(SEED)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Device: {device}")
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Loading model...")
    model, meta = load_model(MODEL_JSON, MODEL_PT, device)
    print(f"  {meta.get('model_class')}, arch={meta['arch']}, "
          f"h={meta['hidden_size']}, n_dyn={meta['n_dynamic']}, "
          f"n_stat={meta['n_static']}")
    assert meta['hidden_size'] == HIDDEN_SIZE, \
        f"HIDDEN_SIZE={HIDDEN_SIZE} but model hidden_size={meta['hidden_size']}"

    # The scaler is fitted on the training set and reused for the test set.
    print("Loading data...")
    (Xs_tr, Xd_tr, Y_tr, len_tr, scaler, _, _, pk_tr, ts_tr) = load_sequences(TRAIN_CSV)
    assert Xd_tr.shape[-1] == meta['n_dynamic'], \
        (f"Dynamic dim mismatch: data={Xd_tr.shape[-1]}, model={meta['n_dynamic']}. "
         f"Are you pointing at the no-LLR post-only model?")

    if VERIFY_AGAINST_TEST:
        print("Verifying forward pass against saved test predictions...")
        (Xs_te, Xd_te, Y_te, len_te, _, _, _, pk_te, ts_te) = load_sequences(
            TEST_CSV, scaler=scaler)
        verify(model, Xd_te, Xs_te, len_te, pk_te, ts_te, Y_te, device, meta)

    print("Predicting TRAIN (in-sample — geometry only, NOT performance)...")
    df = predict_split(model, Xd_tr, Xs_tr, len_tr, pk_tr, ts_tr, Y_tr,
                       'train', device, meta['hidden_size'])

    out = os.path.join(OUT_DIR, f'{MODEL_TAG}_train.csv')
    df.to_csv(out, index=False)

    n_pos = int((df['y_true'] == 1).sum())
    print(f"  {df[PATIENT_KEY].nunique()} patients, {len(df)} patient-months, "
          f"{n_pos} positive ({100 * n_pos / max(len(df), 1):.1f}%)")
    print(f"  gate g: mean={df['gate'].mean():.3f}  "
          f"p10={df['gate'].quantile(.10):.3f}  "
          f"p50={df['gate'].quantile(.50):.3f}  "
          f"p90={df['gate'].quantile(.90):.3f}")
    print(f"  -> {out}")


if __name__ == '__main__':
    main()