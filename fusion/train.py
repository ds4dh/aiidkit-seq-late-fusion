"""Training of the neural models with masked binary cross-entropy and early stopping."""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score

from fusion_config import (
    EPOCHS, BATCH_SIZE, LR, WEIGHT_DECAY, EARLY_STOPPING, GRAD_CLIP,
    SCHEDULER_PATIENCE, SCHEDULER_FACTOR, USE_CLASS_WEIGHTING
)


def set_seed(seed):
    """Set the random seeds of PyTorch and NumPy."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _train_loop(model, Xs_tr, Xd_tr, Y_tr, Xs_val, Xd_val, Y_val,
                forward_fn, epochs, batch_size, lr, weight_decay,
                grad_clip, scheduler_patience, scheduler_factor,
                early_stopping_patience, device):
    """Train a model and return it with the weights of the best validation AUROC.

    forward_fn(model, xd, xs) defines how baseline predictors are passed to the model.
    Padded (-1) and censored (-100) time steps are excluded from the loss.
    Positive time steps are weighted by inverse class frequency if USE_CLASS_WEIGHTING is True.
    """
    model.to(device)

    if USE_CLASS_WEIGHTING:
        y_flat = Y_tr[(Y_tr == 0) | (Y_tr == 1)]
        n_pos = (y_flat == 1).sum().item()
        n_neg = (y_flat == 0).sum().item()
        pos_weight = torch.tensor([n_neg / (n_pos + 1e-6)], dtype=torch.float32).to(device)
    else:
        pos_weight = torch.tensor([1.0], dtype=torch.float32).to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction='none')
    optimizer  = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max',
                                                           patience=scheduler_patience,
                                                           factor=scheduler_factor)
    loader     = DataLoader(TensorDataset(Xd_tr, Xs_tr, Y_tr),
                            batch_size=batch_size, shuffle=True)

    best_val_auc, best_state = -1.0, None
    epochs_no_improve = 0
    last_epoch = 0

    for epoch in range(epochs):
        last_epoch = epoch
        model.train()
        total_loss = 0.0
        for xd, xs, y in loader:
            xd, xs, y = xd.to(device), xs.to(device), y.to(device)
            optimizer.zero_grad()
            logits = forward_fn(model, xd, xs)
            mask   = ((y == 0) | (y == 1)).float()
            loss   = (criterion(logits, y.clamp(0, 1)) * mask).sum() / (mask.sum() + 1e-6)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        with torch.no_grad():
            xd_v, xs_v, y_v = Xd_val.to(device), Xs_val.to(device), Y_val.to(device)
            lv = forward_fn(model, xd_v, xs_v)
            mv = ((y_v == 0) | (y_v == 1))
            mvf = mv.float()
            val_loss = (criterion(lv, y_v.clamp(0, 1)) * mvf).sum() / (mvf.sum() + 1e-6)
            val_auc = roc_auc_score(y_v[mv].cpu().numpy(),
                                    torch.sigmoid(lv)[mv].cpu().numpy())

        scheduler.step(val_auc)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if (epoch + 1) % 10 == 0:
            print(f"    Epoch {epoch + 1:3d}/{epochs} | "
                  f"train={total_loss / len(loader):.4f} | val={val_loss:.4f} | "
                  f"auc={val_auc:.4f} | "
                  f"no_improve={epochs_no_improve}/{early_stopping_patience}")

        if epochs_no_improve >= early_stopping_patience:
            print(f"    Early stopping at epoch {epoch + 1}")
            break

    model.load_state_dict(best_state)
    print(f"    Best val AUROC: {best_val_auc:.4f} (stopped at epoch {last_epoch + 1})")
    return model


def train_seq(model, Xs_tr, Xd_tr, Y_tr, Xs_val, Xd_val, Y_val,
              epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR,
              weight_decay=WEIGHT_DECAY, grad_clip=GRAD_CLIP,
              scheduler_patience=SCHEDULER_PATIENCE,
              scheduler_factor=SCHEDULER_FACTOR,
              early_stopping_patience=EARLY_STOPPING,
              device='cpu'):
    """Train a SeqClassifier; baseline predictors are passed only if static_size > 0."""
    def forward_fn(m, xd, xs):
        return m(xd, xs if m.static_size > 0 else None)
    return _train_loop(model, Xs_tr, Xd_tr, Y_tr, Xs_val, Xd_val, Y_val,
                       forward_fn, epochs, batch_size, lr, weight_decay,
                       grad_clip, scheduler_patience, scheduler_factor,
                       early_stopping_patience, device)


def train_model(model, Xs_tr, Xd_tr, Y_tr, Xs_val, Xd_val, Y_val,
                epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR,
                weight_decay=WEIGHT_DECAY, grad_clip=GRAD_CLIP,
                scheduler_patience=SCHEDULER_PATIENCE,
                scheduler_factor=SCHEDULER_FACTOR,
                early_stopping_patience=EARLY_STOPPING,
                device='cpu'):
    """Train a late-fusion model (Late-Linear or Late-Gated)."""
    def forward_fn(m, xd, xs):
        return m(xd, xs)
    return _train_loop(model, Xs_tr, Xd_tr, Y_tr, Xs_val, Xd_val, Y_val,
                       forward_fn, epochs, batch_size, lr, weight_decay,
                       grad_clip, scheduler_patience, scheduler_factor,
                       early_stopping_patience, device)