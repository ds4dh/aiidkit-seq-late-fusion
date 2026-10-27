"""Training of the pathogen-specific Late-Gated models.

One model per target in TARGETS is trained for every seed, with feature set v3.8.
Model weights and validation and test predictions are saved in OUT_SEQ_<cell>/<target>/.
"""

import os
import numpy as np
import torch
import warnings
warnings.filterwarnings('ignore')

from fusion_config import (
    TRAIN_CSV, VAL_CSV, TEST_CSV, SEEDS, TARGETS,
    HIDDEN_SIZES, EPOCHS, BATCH_SIZE, LR, EARLY_STOPPING,
    OUT_SEQ, ARCHS, ARCH_REGISTRY
)
from data import load_sequences
from train import set_seed, train_seq, train_model
from metrics import get_seq_probs_labels, get_probs_labels
from io_utils import save_model, save_predictions

train_fns = {'train_seq': train_seq, 'train_model': train_model}


# Helpers

def _flatten_and_filter(patientkeys, time_steps, Y):
    """Flatten patient keys and time steps and keep the time steps with a 0/1 label.

    The mask is the same as in metrics.get_seq_probs_labels and metrics.get_probs_labels.
    """
    Y_np = Y.numpy()
    pk_flat = np.array(patientkeys).flatten()
    ts_flat = np.array(time_steps).flatten()
    y_flat = Y_np.flatten()
    mask_flat = (y_flat != -1)
    y_filtered = y_flat[mask_flat]
    valid = (y_filtered == 0) | (y_filtered == 1)
    pk_out = pk_flat[mask_flat][valid]
    ts_out = ts_flat[mask_flat][valid]
    return pk_out.tolist(), ts_out.tolist()


# Training

def _get_probs_labels_generic(model, Xd, Xs, Y, device, train_fn_name):
    """Return predicted probabilities and labels with the extractor that matches the model type."""
    if train_fn_name == 'train_seq':
        return get_seq_probs_labels(model, Xd, Xs, Y, device)
    else:
        return get_probs_labels(model, Xd, Xs, Y, device)


def run_config(config_name, model_factory, train_fn_name, arch,
               n_dynamic, n_static, hidden_size,
               Xs_tr, Xd_tr, Y_tr,
               Xs_val, Xd_val, Y_val,
               Xs_te, Xd_te, Y_te,
               seeds, device, output_dir,
               pk_val, ts_val, pk_te, ts_te, use_llr=False):
    """Train one model configuration for all seeds and save weights and predictions.

    Files are named <config>_h<hidden size>_seed<seed>, e.g. Late-Gated_h64_seed42.csv.
    """
    train_fn = train_fns[train_fn_name]
    label = f"{config_name}(h={hidden_size})"

    save_name = f'{config_name}_h{hidden_size}'

    for seed in seeds:
        print(f"\n  [{label}] Seed {seed}:")
        set_seed(seed)
        model = model_factory(arch, n_dynamic, n_static, hidden_size)
        model = train_fn(model, Xs_tr, Xd_tr, Y_tr,
                         Xs_val, Xd_val, Y_val,
                         epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR,
                         device=device, early_stopping_patience=EARLY_STOPPING)

        val_probs, val_labels = _get_probs_labels_generic(
            model, Xd_val, Xs_val, Y_val, device, train_fn_name)
        te_probs, te_labels = _get_probs_labels_generic(
            model, Xd_te, Xs_te, Y_te, device, train_fn_name)

        extra_meta = {
            'model_class': config_name,
            'arch': arch,
            'hidden_size': hidden_size,
            'n_dynamic': n_dynamic,
            'n_static': n_static,
            'use_llr': use_llr,
        }
        save_model(model, save_name, seed, output_dir,
                   extra_meta=extra_meta)

        save_predictions(pk_val, ts_val, val_labels, val_probs,
                         save_name, seed, output_dir, split='val')
        save_predictions(pk_te, ts_te, te_labels, te_probs,
                         save_name, seed, output_dir)


def run_all_configs(Xs_tr, Xd_tr, Y_tr,
                    Xs_val, Xd_val, Y_val,
                    Xs_te, Xd_te, Y_te,
                    n_dynamic, n_static, arch,
                    seeds, device, output_dir,
                    pk_val, ts_val, pk_te, ts_te, use_llr=False):
    """Train every model in ARCH_REGISTRY at every hidden size for one recurrent cell."""
    os.makedirs(output_dir, exist_ok=True)

    for config_name, model_factory, train_fn_name in ARCH_REGISTRY:
        for hs in HIDDEN_SIZES:
            print(f"\n{'─'*60}")
            print(f"  Config: {config_name}  arch={arch}  hidden_size={hs}")
            print(f"{'─'*60}")

            run_config(
                config_name, model_factory, train_fn_name, arch,
                n_dynamic, n_static, hs,
                Xs_tr, Xd_tr, Y_tr,
                Xs_val, Xd_val, Y_val,
                Xs_te, Xd_te, Y_te,
                seeds, device, output_dir,
                pk_val, ts_val, pk_te, ts_te, use_llr=use_llr)


# Main

def main():
    """Train every target, recurrent cell and seed."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n{'='*65}")
    print(f"  Pathogen-group models — Archs={ARCHS}  Hidden={HIDDEN_SIZES}  Device={device}")
    print(f"  Targets={list(TARGETS)}  Seeds={SEEDS}")
    print(f"{'='*65}\n")

    for target_name, target_col in TARGETS.items():
        print(f"\n{'#'*65}\n  TARGET: {target_name}  ({target_col})\n{'#'*65}")

        Xs_tr, Xd_tr, Y_tr, _, scaler, _, _, _, _ = \
            load_sequences(TRAIN_CSV, target_col=target_col)
        Xs_val, Xd_val, Y_val, _, _, _, _, pk_val, ts_val = \
            load_sequences(VAL_CSV, scaler=scaler, max_len=Xd_tr.shape[1], target_col=target_col)
        Xs_te, Xd_te, Y_te, _, _, _, _, pk_te, ts_te = \
            load_sequences(TEST_CSV, scaler=scaler, max_len=Xd_tr.shape[1], target_col=target_col)

        n_static, n_dynamic = Xs_tr.shape[1], Xd_tr.shape[2]
        print(f"  n_static={n_static}  n_dynamic={n_dynamic}  "
              f"train positives={int((Y_tr == 1).sum())}  val positives={int((Y_val == 1).sum())}")

        pk_val_flat, ts_val_flat = _flatten_and_filter(pk_val, ts_val, Y_val)
        pk_te_flat, ts_te_flat = _flatten_and_filter(pk_te, ts_te, Y_te)

        for arch in ARCHS:
            out_dir = os.path.join(f'{OUT_SEQ}_{arch}', target_name)
            run_all_configs(
                Xs_tr, Xd_tr, Y_tr, Xs_val, Xd_val, Y_val, Xs_te, Xd_te, Y_te,
                n_dynamic, n_static, arch, SEEDS, device, out_dir,
                pk_val_flat, ts_val_flat, pk_te_flat, ts_te_flat, use_llr=False)

    print(f"\n  All outputs saved under: {OUT_SEQ}_<arch>/<target>/\n")


if __name__ == '__main__':
    main()