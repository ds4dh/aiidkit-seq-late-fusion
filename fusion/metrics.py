"""Performance metrics and threshold selection."""

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss, average_precision_score


def expected_calibration_error(y_true, probs, n_bins=10):
    """Return the expected calibration error over equal-width bins."""
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (probs >= bin_edges[i]) & (probs <= bin_edges[i + 1])
        else:
            mask = (probs >= bin_edges[i]) & (probs < bin_edges[i + 1])
        if mask.sum() == 0:
            continue
        bin_acc = y_true[mask].mean()
        bin_conf = probs[mask].mean()
        ece += mask.sum() * abs(bin_acc - bin_conf)
    return ece / len(y_true)


def find_best_threshold(y_true, probs, min_specificity=0.90):
    """Return the threshold with the highest sensitivity at specificity >= min_specificity."""
    fpr, tpr, thresholds = roc_curve(y_true, probs)
    spec = 1 - fpr
    mask = spec >= min_specificity
    if not mask.any():
        idx = np.argmin(np.abs(spec - min_specificity))
        return float(thresholds[idx])
    best_idx = np.argmax(tpr[mask])
    return float(thresholds[mask][best_idx])


def find_threshold_at_sensitivity(y_true, probs, min_sensitivity=0.80):
    """Return the threshold with the highest specificity at sensitivity >= min_sensitivity."""
    fpr, tpr, thresholds = roc_curve(y_true, probs)
    spec = 1 - fpr
    mask = tpr >= min_sensitivity
    if not mask.any():
        idx = np.argmin(np.abs(tpr - min_sensitivity))
        return float(thresholds[idx])
    best_idx = np.argmax(spec[mask])
    return float(thresholds[mask][best_idx])


def compute_metrics(y_true, probs, threshold, name, op_point='spec90'):
    """Return AUROC, AUPRC, sensitivity, specificity, Brier score, ECE and the threshold.

    op_point ('spec90' or 'sens80') sets the suffix of the threshold-dependent keys.
    """
    auroc = roc_auc_score(y_true, probs)
    auprc = average_precision_score(y_true, probs)

    preds = (probs >= threshold).astype(int)
    tp = int(((preds == 1) & (y_true == 1)).sum())
    fn = int(((preds == 0) & (y_true == 1)).sum())
    tn = int(((preds == 0) & (y_true == 0)).sum())
    fp = int(((preds == 1) & (y_true == 0)).sum())

    sens = tp / (tp + fn + 1e-9)
    spec = tn / (tn + fp + 1e-9)

    brier = brier_score_loss(y_true, probs)
    ece   = expected_calibration_error(y_true, probs)

    print(f"  [{name:35s}] AUROC={auroc:.4f}  AUPRC={auprc:.4f}  "
          f"Sens={sens:.4f}  Spec={spec:.4f}  "
          f"Brier={brier:.4f}  ECE={ece:.4f}  "
          f"(thr={threshold:.3f}, op={op_point})")

    return {'name': name, 'AUROC': auroc, 'AUPRC': auprc,
            f'Sens_at_{op_point}': sens,
            f'Spec_at_{op_point}': spec,
            'Brier': brier, 'ECE': ece,
            f'Thr_{op_point}': threshold}


def get_seq_probs_labels(model, Xd, Xs, Y, device):
    """Return predicted probabilities and labels of a SeqClassifier for non-padded time steps."""
    model.eval()
    with torch.no_grad():
        logits = model(Xd.to(device),
                       Xs.to(device) if model.static_size > 0 else None)
        probs  = torch.sigmoid(logits).cpu().numpy()
    Y_np   = Y.numpy()
    mask   = (Y_np != -1)
    y_true = Y_np[mask].astype(int)
    y_prob = probs[mask]
    valid  = (y_true == 0) | (y_true == 1)
    return y_prob[valid], y_true[valid]


def get_probs_labels(model, Xd, Xs, Y, device):
    """Return predicted probabilities and labels of a late-fusion model for non-padded time steps."""
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(Xd.to(device), Xs.to(device))).cpu().numpy()
    Y_np   = Y.numpy()
    mask   = (Y_np != -1)
    y_true = Y_np[mask].astype(int)
    y_prob = probs[mask]
    valid  = (y_true == 0) | (y_true == 1)
    return y_prob[valid], y_true[valid]