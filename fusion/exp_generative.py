"""Training of the generative GRUs and computation of the log error-ratio feature.

G+ is trained on transitions from positive training patient-months and G- on transitions from negative ones.
Validation loss is used only for early stopping.
The log error-ratio is log((e- + eps) / (e+ + eps)) and is 0 at the first time step.
It is standardized on the training set and saved for exp_seq.py.
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
import joblib
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from fusion_config import (
    TRAIN_CSV, VAL_CSV, TEST_CSV,
    GEN_HIDDEN, GEN_EPOCHS, GEN_LR, GEN_BATCH, GEN_PATIENCE,
    OUT_GENERATIVE, DYNAMIC_CONT,
)
from data import load_sequences
from models import GenerativeGRU
from train import set_seed


# Generative GRU training

def train_generative_gru(X_dyn, Y, label_value, input_size, n_cont,
                         X_dyn_val=None, Y_val=None,
                         hidden_size=GEN_HIDDEN, device='cpu',
                         epochs=GEN_EPOCHS, lr=GEN_LR,
                         batch_size=GEN_BATCH, patience=GEN_PATIENCE):
    """Train a generative GRU on the transitions from time steps with the given label.

    Returns the model with the lowest validation loss and the training losses.
    """
    model = GenerativeGRU(input_size, n_cont, hidden_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=3, factor=0.5)

    Y_np = Y.numpy()
    mask = ((Y_np == label_value)).astype(np.float32)
    valid = (Y_np != -1).astype(np.float32)
    mask = mask * valid

    mask_tensor = torch.tensor(mask, dtype=torch.float32)
    loader = DataLoader(
        TensorDataset(X_dyn, mask_tensor),
        batch_size=batch_size, shuffle=True)

    best_loss, best_state = float('inf'), None
    no_improve = 0
    losses = []

    print(f"    Training generative GRU (label={label_value}, "
          f"n_positive_steps={int(mask.sum())}) ...")

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for xd, m in loader:
            xd, m = xd.to(device), m.to(device)
            optimizer.zero_grad()
            preds = model(xd)
            # The output at step t predicts the input at step t + 1.
            pred_t = preds[:, :-1, :]
            true_t = xd[:, 1:, :].detach()
            m_t = m[:, :-1]

            pred_cont = pred_t[:, :, :n_cont]
            true_cont = true_t[:, :, :n_cont]
            step_loss = ((pred_cont - true_cont) ** 2).mean(dim=-1)

            if n_cont < input_size:
                pred_bin = pred_t[:, :, n_cont:]
                true_bin = torch.clamp(true_t[:, :, n_cont:], 0.0, 1.0)
                step_bin = torch.nn.functional.binary_cross_entropy_with_logits(
                    pred_bin, true_bin, reduction='none').mean(dim=-1)
                step_loss = step_loss + step_bin

            loss = (step_loss * m_t).sum() / (m_t.sum() + 1e-9)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        losses.append(avg_loss)

        if X_dyn_val is not None:
            model.eval()
            with torch.no_grad():
                val_preds = model(X_dyn_val.to(device))
                val_pred_t = val_preds[:, :-1, :]
                val_true_t = X_dyn_val[:, 1:, :].to(device)
                Y_val_np = Y_val.numpy()
                val_mask = ((Y_val_np == label_value) * (Y_val_np != -1)).astype(np.float32)
                val_m_t = torch.tensor(val_mask[:, :-1], dtype=torch.float32).to(device)

                val_p_cont = val_pred_t[:, :, :n_cont]
                val_t_cont = val_true_t[:, :, :n_cont]
                val_step = ((val_p_cont - val_t_cont) ** 2).mean(dim=-1)

                if n_cont < input_size:
                    val_p_bin = val_pred_t[:, :, n_cont:]
                    val_t_bin = torch.clamp(val_true_t[:, :, n_cont:], 0.0, 1.0)
                    val_step_bin = torch.nn.functional.binary_cross_entropy_with_logits(
                        val_p_bin, val_t_bin, reduction='none').mean(dim=-1)
                    val_step = val_step + val_step_bin

                monitor_loss = (val_step * val_m_t).sum() / (val_m_t.sum() + 1e-9)
                monitor_loss = monitor_loss.item()
        else:
            monitor_loss = avg_loss

        scheduler.step(monitor_loss)

        if monitor_loss < best_loss:
            best_loss = monitor_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if (epoch + 1) % 10 == 0:
            print(f"      Epoch {epoch + 1:3d}/{epochs} | loss={avg_loss:.5f} | "
                  f"no_improve={no_improve}/{patience}")

        if no_improve >= patience:
            print(f"      Early stopping at epoch {epoch + 1}")
            break

    model.load_state_dict(best_state)
    model.eval()
    print(f"    Best loss: {best_loss:.5f}")
    return model, losses


# Log error-ratio

def compute_llr_features(X_dyn, gru_pos, gru_neg, device, eps=1e-6):
    """Return the log error-ratio of each time step, shape (B, T, 1)."""
    gru_pos.eval()
    gru_neg.eval()

    with torch.no_grad():
        xd = X_dyn.to(device)
        mse_pos = gru_pos.compute_step_mse(xd).cpu()
        mse_neg = gru_neg.compute_step_mse(xd).cpu()

    llr = torch.log((mse_neg + eps) / (mse_pos + eps))

    pad = torch.zeros(llr.shape[0], 1)
    llr_pad = torch.cat([pad, llr], dim=1)

    return llr_pad.unsqueeze(-1)


def plot_llr_distribution(llr_dyn_raw, Y, output_dir):
    """Plot the distribution of the unstandardized log error-ratio by label and return the mean difference."""
    Y_np   = Y.numpy()
    llr_np = llr_dyn_raw[:, :, 0].numpy()

    mask_pos = (Y_np == 1)
    mask_neg = (Y_np == 0)

    llr_pos = llr_np[mask_pos]
    llr_neg = llr_np[mask_neg]

    p1, p99 = np.percentile(np.concatenate([llr_pos, llr_neg]), [1, 99])
    llr_pos = llr_pos[(llr_pos > p1) & (llr_pos < p99)]
    llr_neg = llr_neg[(llr_neg > p1) & (llr_neg < p99)]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ax = axes[0]
    ax.hist(llr_neg, bins=80, alpha=0.7, color='#1976D2',
            label=f'No infection (n={len(llr_neg):,})', density=True)
    ax.hist(llr_pos, bins=80, alpha=0.7, color='#d62728',
            label=f'Infection (n={len(llr_pos):,})', density=True)
    ax.axvline(0, color='black', linestyle='--', alpha=0.5)
    ax.set_xlabel('Instantaneous LLR (log MSE_neg / MSE_pos)')
    ax.set_ylabel('Density')
    ax.set_title('LLR Distribution by Class\n(>0 = looks like infection)')
    ax.legend()

    ax = axes[1]
    ax.boxplot([llr_neg, llr_pos], labels=['No infection', 'Infection'])
    ax.axhline(0, color='black', linestyle='--', alpha=0.5)
    ax.set_ylabel('LLR value')
    ax.set_title('LLR Box Plot\n(separation = useful feature)')

    mean_pos = llr_pos.mean()
    mean_neg = llr_neg.mean()
    effect   = mean_pos - mean_neg
    print(f"\n  ── LLR Sanity Check ──")
    print(f"  Mean Instant LLR (infection=1):  {mean_pos:.4f}")
    print(f"  Mean Instant LLR (infection=0):  {mean_neg:.4f}")
    print(f"  Mean difference:                 {effect:.4f}")
    print(f"  → {'GOOD separation' if abs(effect) > 0.1 else 'WEAK separation — LLR may not help much'}")

    plt.suptitle('LLR Feature Sanity Check — Does it separate classes?',
                 fontsize=11, y=1.02)
    plt.tight_layout()
    path = os.path.join(output_dir, 'llr_distribution.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")

    return float(effect)


# Main

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(OUT_GENERATIVE, exist_ok=True)
    os.makedirs(os.path.join(OUT_GENERATIVE, 'saved_models'), exist_ok=True)

    print(f"\n{'='*65}")
    print(f"  Generative GRU — Train + Compute LLR Features")
    print(f"  Device={device}")
    print(f"{'='*65}\n")

    print("── Step 1: Loading data ──")
    Xs_tr, Xd_tr, Y_tr, len_tr, scaler, static_feat, dynamic_feat, _, _ = \
        load_sequences(TRAIN_CSV)
    Xs_val, Xd_val, Y_val, len_val, _, _, _, _, _ = \
        load_sequences(VAL_CSV, scaler=scaler, max_len=Xd_tr.shape[1])
    Xs_te, Xd_te, Y_te, len_te, _, _, _, _, _ = \
        load_sequences(TEST_CSV, scaler=scaler, max_len=Xd_tr.shape[1])

    n_dynamic = Xd_tr.shape[2]
    n_cont = len([f for f in DYNAMIC_CONT if f in dynamic_feat])

    print("── Step 2: Training generative GRUs ──")
    set_seed(42)

    gru_pos, losses_pos = train_generative_gru(
        Xd_tr, Y_tr, label_value=1,
        input_size=n_dynamic, n_cont=n_cont, X_dyn_val=Xd_val, Y_val=Y_val,
        hidden_size=GEN_HIDDEN, device=device)

    gru_neg, losses_neg = train_generative_gru(
        Xd_tr, Y_tr, label_value=0,
        input_size=n_dynamic, n_cont=n_cont, X_dyn_val=Xd_val, Y_val=Y_val,
        hidden_size=GEN_HIDDEN, device=device)

    torch.save(gru_pos.state_dict(),
               os.path.join(OUT_GENERATIVE, 'saved_models', 'gru_pos.pt'))
    torch.save(gru_neg.state_dict(),
               os.path.join(OUT_GENERATIVE, 'saved_models', 'gru_neg.pt'))

    max_len = max(len(losses_pos), len(losses_neg))
    gen_df = pd.DataFrame({
        'epoch': list(range(max_len)),
        'loss_pos': losses_pos + [np.nan] * (max_len - len(losses_pos)),
        'loss_neg': losses_neg + [np.nan] * (max_len - len(losses_neg)),
    })
    gen_df.to_csv(os.path.join(OUT_GENERATIVE, 'generative_gru_losses.csv'), index=False)
    print(f"  Generative GRU training complete.\n")

    print("── Step 4: Computing instantaneous LLR features ──")
    llr_inst_tr  = compute_llr_features(Xd_tr,  gru_pos, gru_neg,  device)
    llr_inst_val = compute_llr_features(Xd_val, gru_pos, gru_neg, device)
    llr_inst_te  = compute_llr_features(Xd_te,  gru_pos, gru_neg,  device)

    print("── Step 5: LLR sanity check (raw) ──")
    effect = plot_llr_distribution(llr_inst_tr, Y_tr, OUT_GENERATIVE)

    print("\n── Step 6: Standardizing LLR features ──")
    valid_mask_tr = (torch.arange(llr_inst_tr.shape[1]).unsqueeze(0)
                     < len_tr.unsqueeze(1))
    valid_vals = llr_inst_tr[valid_mask_tr].numpy()

    llr_scaler = StandardScaler()
    llr_scaler.fit(valid_vals)

    B_tr, T_tr, _ = llr_inst_tr.shape
    llr_inst_tr_np = llr_inst_tr.numpy().reshape(-1, 1)
    llr_inst_tr_np = llr_scaler.transform(llr_inst_tr_np).reshape(B_tr, T_tr, 1)
    llr_inst_tr = torch.tensor(llr_inst_tr_np, dtype=torch.float32)

    B_val, T_val, _ = llr_inst_val.shape
    llr_inst_val_np = llr_inst_val.numpy().reshape(-1, 1)
    llr_inst_val_np = llr_scaler.transform(llr_inst_val_np).reshape(B_val, T_val, 1)
    llr_inst_val = torch.tensor(llr_inst_val_np, dtype=torch.float32)

    B_te, T_te, _ = llr_inst_te.shape
    llr_inst_te_np = llr_inst_te.numpy().reshape(-1, 1)
    llr_inst_te_np = llr_scaler.transform(llr_inst_te_np).reshape(B_te, T_te, 1)
    llr_inst_te = torch.tensor(llr_inst_te_np, dtype=torch.float32)

    # Padded time steps are set back to 0 after standardization.
    llr_inst_tr *= valid_mask_tr.unsqueeze(-1).float()
    llr_inst_val *= (torch.arange(T_val).unsqueeze(0)
                     < len_val.unsqueeze(1)).unsqueeze(-1).float()
    llr_inst_te *= (torch.arange(T_te).unsqueeze(0)
                    < len_te.unsqueeze(1)).unsqueeze(-1).float()

    print("── Step 7: Saving LLR tensors and scaler ──")
    torch.save(llr_inst_tr,  os.path.join(OUT_GENERATIVE, 'llr_train.pt'))
    torch.save(llr_inst_val, os.path.join(OUT_GENERATIVE, 'llr_val.pt'))
    torch.save(llr_inst_te,  os.path.join(OUT_GENERATIVE, 'llr_test.pt'))
    joblib.dump(llr_scaler, os.path.join(OUT_GENERATIVE, 'llr_scaler.pkl'))

    print(f"  LLR train shape: {llr_inst_tr.shape}")
    print(f"  LLR val shape:   {llr_inst_val.shape}")
    print(f"  LLR test shape:  {llr_inst_te.shape}")
    print(f"\n  All outputs saved to: {OUT_GENERATIVE}/\n")


if __name__ == '__main__':
    main()