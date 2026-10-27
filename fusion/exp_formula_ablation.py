"""Comparison of alternative ways to combine the errors of the two generative GRUs.

Late-Gated (GRU, hidden size 64) is trained with one extra longitudinal predictor per formula.
All formulas use the same frozen generative GRUs from exp_generative.py.
F0 is the log error-ratio used in the manuscript.

Formulas:
  F0: log(e- / e+)
  F1: exp(-e+) / (exp(-e+) + exp(-e-))
  F2: e- - e+
  F3: (e- - e+) / (e- + e+)
  F5: F1 with temperature 0.1, 0.5 or 1.0

Usage:
    python exp_formula_ablation.py
    python exp_formula_ablation.py --formulas F0 F3
"""

import os
import argparse
import warnings

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

warnings.filterwarnings('ignore')

from fusion_config import (
    TRAIN_CSV, VAL_CSV, TEST_CSV, SEEDS,
    GEN_HIDDEN, OUT_GENERATIVE, DYNAMIC_CONT,
    MIN_SPECIFICITY,
)
from data import load_sequences
from models import GenerativeGRU, LateGated
from train import set_seed, train_model
from exp_generative import train_generative_gru


# Settings

ARCH        = 'gru'
HIDDEN_SIZE = 64
OUTPUT_ROOT = 'outputs_final/formula_ablation_late_gated'


# Formulas

def _pad_and_expand(instant_t_minus_1, pad_value=0.0):
    """Pad values of shape (B, T-1) at t = 0 and return shape (B, T, 1)."""
    B = instant_t_minus_1.shape[0]
    pad = torch.full((B, 1), pad_value)
    full = torch.cat([pad, instant_t_minus_1], dim=1)
    return full.unsqueeze(-1)


def _mse_pos_neg(X_dyn, gru_pos, gru_neg, device):
    """Return the prediction errors of G+ and G-, each of shape (B, T-1)."""
    gru_pos.eval(); gru_neg.eval()
    with torch.no_grad():
        xd = X_dyn.to(device)
        mse_pos = gru_pos.compute_step_mse(xd).cpu()
        mse_neg = gru_neg.compute_step_mse(xd).cpu()
    return mse_pos, mse_neg


def compute_F0_log_ratio(X_dyn, gru_pos, gru_neg, lengths, device, eps=1e-6):
    """F0: log(e- / e+), as in exp_generative.compute_llr_features."""
    mse_pos, mse_neg = _mse_pos_neg(X_dyn, gru_pos, gru_neg, device)
    llr = torch.log((mse_neg + eps) / (mse_pos + eps))
    return _pad_and_expand(llr, pad_value=0.0)


def compute_F1_softmax(X_dyn, gru_pos, gru_neg, lengths, device, eps=1e-6):
    """F1: softmax of the negative errors, in [0, 1]."""
    mse_pos, mse_neg = _mse_pos_neg(X_dyn, gru_pos, gru_neg, device)
    a, b = -mse_pos, -mse_neg
    m = torch.max(a, b)
    ea, eb = torch.exp(a - m), torch.exp(b - m)
    p = ea / (ea + eb + eps)
    return _pad_and_expand(p, pad_value=0.5)


def compute_F2_signed_diff(X_dyn, gru_pos, gru_neg, lengths, device, eps=1e-6):
    """F2: e- - e+."""
    mse_pos, mse_neg = _mse_pos_neg(X_dyn, gru_pos, gru_neg, device)
    diff = mse_neg - mse_pos
    return _pad_and_expand(diff, pad_value=0.0)


def compute_F3_normalized_contrast(X_dyn, gru_pos, gru_neg, lengths, device, eps=1e-6):
    """F3: (e- - e+) / (e- + e+), in [-1, 1]."""
    mse_pos, mse_neg = _mse_pos_neg(X_dyn, gru_pos, gru_neg, device)
    contrast = (mse_neg - mse_pos) / (mse_neg + mse_pos + eps)
    return _pad_and_expand(contrast, pad_value=0.0)


def compute_F5_temp_softmax(X_dyn, gru_pos, gru_neg, lengths, device,
                            temperature=0.1, eps=1e-6):
    """F5: softmax of the negative errors divided by a temperature."""
    mse_pos, mse_neg = _mse_pos_neg(X_dyn, gru_pos, gru_neg, device)
    a, b = -mse_pos / temperature, -mse_neg / temperature
    m = torch.max(a, b)
    ea, eb = torch.exp(a - m), torch.exp(b - m)
    p = ea / (ea + eb + eps)
    return _pad_and_expand(p, pad_value=0.5)


FORMULA_REGISTRY = {
    'F0':      {'name': 'F0-LogRatio',
                'desc': 'log(MSE_neg / MSE_pos)',
                'fn':   compute_F0_log_ratio},
    'F1':      {'name': 'F1-Softmax',
                'desc': 'exp(-MSE_pos) / (exp(-MSE_pos)+exp(-MSE_neg))',
                'fn':   compute_F1_softmax},
    'F2':      {'name': 'F2-SignedDiff',
                'desc': 'MSE_neg - MSE_pos',
                'fn':   compute_F2_signed_diff},
    'F3':      {'name': 'F3-Contrast',
                'desc': '(MSE_neg - MSE_pos) / (MSE_neg + MSE_pos)',
                'fn':   compute_F3_normalized_contrast},
    'F5-t0.1': {'name': 'F5-Softmax(τ=0.1)',
                'desc': 'temperature-scaled softmax, τ=0.1',
                'fn':   lambda X, gp, gn, l, d:
                            compute_F5_temp_softmax(X, gp, gn, l, d, temperature=0.1)},
    'F5-t0.5': {'name': 'F5-Softmax(τ=0.5)',
                'desc': 'temperature-scaled softmax, τ=0.5',
                'fn':   lambda X, gp, gn, l, d:
                            compute_F5_temp_softmax(X, gp, gn, l, d, temperature=0.5)},
    'F5-t1.0': {'name': 'F5-Softmax(τ=1.0)',
                'desc': 'temperature-scaled softmax, τ=1.0',
                'fn':   lambda X, gp, gn, l, d:
                            compute_F5_temp_softmax(X, gp, gn, l, d, temperature=1.0)},
}


# Standardization

def standardize_llr(llr_tr, llr_val, llr_te, len_tr, len_val, len_te):
    """Standardize the feature on non-padded training time steps and set padded steps to 0."""
    valid_tr = (torch.arange(llr_tr.shape[1]).unsqueeze(0) < len_tr.unsqueeze(1))
    valid_vals = llr_tr[valid_tr]
    mean = valid_vals.mean(dim=0)
    std  = valid_vals.std(dim=0) + 1e-8

    print(f"    Ch00  mean={mean[0]:+.4f}  std={std[0]:.4f}")

    llr_tr  = (llr_tr  - mean) / std
    llr_val = (llr_val - mean) / std
    llr_te  = (llr_te  - mean) / std

    llr_tr  *= valid_tr.unsqueeze(-1).float()
    llr_val *= (torch.arange(llr_val.shape[1]).unsqueeze(0)
                < len_val.unsqueeze(1)).unsqueeze(-1).float()
    llr_te  *= (torch.arange(llr_te.shape[1]).unsqueeze(0)
                < len_te.unsqueeze(1)).unsqueeze(-1).float()
    return llr_tr, llr_val, llr_te


# Evaluation

def get_probs_labels(model, Xd, Xs, Y, device):
    """Return predicted probabilities and labels for non-padded time steps."""
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(Xd.to(device), Xs.to(device))).cpu().numpy()
    Y_np = Y.numpy()
    mask = (Y_np != -1)
    y_true = Y_np[mask].astype(int)
    y_prob = probs[mask]
    valid = (y_true == 0) | (y_true == 1)
    return y_prob[valid], y_true[valid]


def find_best_threshold(y_true, probs, min_specificity=MIN_SPECIFICITY):
    """Return the threshold with the highest sensitivity at specificity >= min_specificity."""
    fpr, tpr, thr = roc_curve(y_true, probs)
    spec = 1 - fpr
    mask = spec >= min_specificity
    if not mask.any():
        idx = np.argmin(np.abs(spec - min_specificity))
        return float(thr[idx])
    best_idx = np.argmax(tpr[mask])
    return float(thr[mask][best_idx])


def compute_metrics(y_true, probs, threshold, name):
    """Return AUROC, AUPRC, sensitivity and specificity at the given threshold."""
    auroc = roc_auc_score(y_true, probs)
    auprc = average_precision_score(y_true, probs)
    preds = (probs >= threshold).astype(int)
    tp = int(((preds == 1) & (y_true == 1)).sum())
    fn = int(((preds == 0) & (y_true == 1)).sum())
    tn = int(((preds == 0) & (y_true == 0)).sum())
    fp = int(((preds == 1) & (y_true == 0)).sum())
    sens = tp / (tp + fn + 1e-9)
    spec = tn / (tn + fp + 1e-9)
    print(f"  [{name:38s}] AUROC={auroc:.4f}  AUPRC={auprc:.4f}  "
          f"Sens={sens:.4f}  Spec={spec:.4f}  thr={threshold:.3f}")
    return {'name': name, 'AUROC': auroc, 'AUPRC': auprc,
            'Sensitivity': sens, 'Specificity': spec, 'Threshold': threshold}


# Generative GRUs

def load_or_train_generative(Xd_tr, Y_tr, Xd_val, Y_val,
                              n_dynamic, n_cont, device):
    """Load the generative GRUs saved by exp_generative.py, or train and save them."""
    saved_dir = os.path.join(OUT_GENERATIVE, 'saved_models')
    pos_path  = os.path.join(saved_dir, 'gru_pos.pt')
    neg_path  = os.path.join(saved_dir, 'gru_neg.pt')

    if os.path.exists(pos_path) and os.path.exists(neg_path):
        print(f"  Loading saved generative GRUs from {saved_dir}/")
        gru_pos = GenerativeGRU(n_dynamic, n_cont, GEN_HIDDEN).to(device)
        gru_neg = GenerativeGRU(n_dynamic, n_cont, GEN_HIDDEN).to(device)
        gru_pos.load_state_dict(torch.load(pos_path, map_location=device))
        gru_neg.load_state_dict(torch.load(neg_path, map_location=device))
        gru_pos.eval(); gru_neg.eval()
        return gru_pos, gru_neg

    print(f"  Saved GRUs not found in {saved_dir}/ — training from scratch...")
    set_seed(42)
    gru_pos, _ = train_generative_gru(
        Xd_tr, Y_tr, label_value=1, input_size=n_dynamic, n_cont=n_cont,
        X_dyn_val=Xd_val, Y_val=Y_val, device=device)
    gru_neg, _ = train_generative_gru(
        Xd_tr, Y_tr, label_value=0, input_size=n_dynamic, n_cont=n_cont,
        X_dyn_val=Xd_val, Y_val=Y_val, device=device)

    os.makedirs(saved_dir, exist_ok=True)
    torch.save(gru_pos.state_dict(), pos_path)
    torch.save(gru_neg.state_dict(), neg_path)
    return gru_pos, gru_neg


# Training

def run_formula(fkey, finfo, gru_pos, gru_neg,
                Xs_tr,  Xd_tr,  Y_tr,  len_tr,
                Xs_val, Xd_val, Y_val, len_val,
                Xs_te,  Xd_te,  Y_te,  len_te,
                n_static, device, out_dir):
    """Train Late-Gated for all seeds with one formula and return the mean and SD across seeds."""
    fname = finfo['name']
    print(f"\n{'═'*72}")
    print(f"  {fname}: {finfo['desc']}")
    print(f"{'═'*72}")

    llr_tr  = finfo['fn'](Xd_tr,  gru_pos, gru_neg, len_tr,  device)
    llr_val = finfo['fn'](Xd_val, gru_pos, gru_neg, len_val, device)
    llr_te  = finfo['fn'](Xd_te,  gru_pos, gru_neg, len_te,  device)

    print(f"  Standardizing 1 channel:")
    llr_tr, llr_val, llr_te = standardize_llr(
        llr_tr, llr_val, llr_te, len_tr, len_val, len_te)

    Xd_tr_aug  = torch.cat([Xd_tr,  llr_tr],  dim=-1)
    Xd_val_aug = torch.cat([Xd_val, llr_val], dim=-1)
    Xd_te_aug  = torch.cat([Xd_te,  llr_te],  dim=-1)
    n_dyn_aug  = Xd_tr_aug.shape[-1]
    print(f"  Augmented dynamic dim: {Xd_tr.shape[-1]} → {n_dyn_aug}")

    seed_results = []
    for seed in SEEDS:
        print(f"\n  [{fname}] Seed {seed}:")
        set_seed(seed)
        model = LateGated(n_dyn_aug, n_static, HIDDEN_SIZE, arch=ARCH)
        model = train_model(
            model, Xs_tr, Xd_tr_aug, Y_tr,
            Xs_val, Xd_val_aug, Y_val, device=device)

        val_probs, val_labels = get_probs_labels(model, Xd_val_aug, Xs_val, Y_val, device)
        threshold = find_best_threshold(val_labels, val_probs)

        te_probs, te_labels = get_probs_labels(model, Xd_te_aug, Xs_te, Y_te, device)
        m = compute_metrics(te_labels, te_probs, threshold, name=f'{fname}(s={seed})')
        m.update({'config': fname, 'formula_key': fkey, 'seed': seed})
        seed_results.append(m)

    pd.DataFrame(seed_results).to_csv(
        os.path.join(out_dir, 'per_seed.csv'), index=False)

    keys = ['AUROC', 'AUPRC', 'Sensitivity', 'Specificity', 'Threshold']
    agg = {'name': fname, 'config': fname, 'formula_key': fkey, 'n_channels': 1}
    for k in keys:
        vals = [r[k] for r in seed_results]
        agg[k]          = float(np.mean(vals))
        agg[f'{k}_std'] = float(np.std(vals))

    print(f"\n  ► {fname}  |  "
          f"AUROC={agg['AUROC']:.4f}±{agg['AUROC_std']:.4f}  "
          f"AUPRC={agg['AUPRC']:.4f}±{agg['AUPRC_std']:.4f}  "
          f"Sens={agg['Sensitivity']:.4f}±{agg['Sensitivity_std']:.4f}")
    return agg


# Plot

def plot_comparison(results, output_dir, baseline_auroc=None):
    """Plot the mean AUROC and AUPRC of each formula."""
    names  = [r['name'] for r in results]
    aurocs = [r['AUROC']  for r in results]
    a_std  = [r['AUROC_std']  for r in results]
    auprcs = [r['AUPRC']  for r in results]
    p_std  = [r['AUPRC_std']  for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(max(14, len(names) * 1.9), 5))

    ax = axes[0]
    ax.bar(range(len(names)), aurocs, yerr=a_std, capsize=5,
           alpha=0.85, color='#2196F3', width=0.6)
    for i, (a, s) in enumerate(zip(aurocs, a_std)):
        ax.text(i, a + s + 0.001, f'{a:.4f}', ha='center', fontsize=7)
    if baseline_auroc is not None:
        ax.axhline(baseline_auroc, ls='--', alpha=0.6, color='red',
                   label=f'F0 baseline = {baseline_auroc:.4f}')
        ax.legend(fontsize=8)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha='right', fontsize=8)
    ax.set_ylabel('AUROC')
    ax.set_title(f'Late-Gated ({ARCH.upper()}, hs={HIDDEN_SIZE}) — AUROC')

    ax = axes[1]
    ax.bar(range(len(names)), auprcs, yerr=p_std, capsize=5,
           alpha=0.85, color='#FF9800', width=0.6)
    for i, (a, s) in enumerate(zip(auprcs, p_std)):
        ax.text(i, a + s + 0.001, f'{a:.4f}', ha='center', fontsize=7)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha='right', fontsize=8)
    ax.set_ylabel('AUPRC')
    ax.set_title(f'Late-Gated ({ARCH.upper()}, hs={HIDDEN_SIZE}) — AUPRC')

    plt.suptitle('LLR Formula Ablation — Late-Gated (instantaneous only)',
                 fontsize=12, y=1.02)
    plt.tight_layout()
    path = os.path.join(output_dir, 'formula_comparison_plot.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


# Main

def parse_args():
    """Parse the command-line arguments."""
    p = argparse.ArgumentParser(description='LLR formula ablation for Late-Gated GRU')
    p.add_argument('--formulas', nargs='+', default=['all'],
                   help='Formulas to test: F0 F1 F2 F3 F5-t0.1 F5-t0.5 F5-t1.0 all')
    p.add_argument('--device', type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')

    formulas_to_run = (list(FORMULA_REGISTRY.keys())
                       if 'all' in args.formulas else args.formulas)

    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    print(f"\n{'='*72}")
    print(f"  LLR FORMULA ABLATION — Late-Gated ({ARCH.upper()}, hs={HIDDEN_SIZE})")
    print(f"  Single instantaneous channel per formula (no cumulative stats)")
    print(f"  Formulas : {', '.join(formulas_to_run)}")
    print(f"  Seeds    : {SEEDS}  (N={len(SEEDS)})")
    print(f"  Device   : {device}")
    print(f"  Out root : {OUTPUT_ROOT}")
    print(f"{'='*72}\n")

    print("── Loading data ──")
    Xs_tr,  Xd_tr,  Y_tr,  len_tr,  scaler, static_feat, dynamic_feat, _, _ = \
        load_sequences(TRAIN_CSV)
    Xs_val, Xd_val, Y_val, len_val, _, _, _, _, _ = \
        load_sequences(VAL_CSV, scaler=scaler, max_len=Xd_tr.shape[1])
    Xs_te,  Xd_te,  Y_te,  len_te,  _, _, _, _, _ = \
        load_sequences(TEST_CSV, scaler=scaler, max_len=Xd_tr.shape[1])

    n_static  = Xs_tr.shape[1]
    n_dynamic = Xd_tr.shape[2]
    n_cont    = len([f for f in DYNAMIC_CONT if f in dynamic_feat])
    print(f"  n_static={n_static}  n_dynamic={n_dynamic}  n_cont={n_cont}\n")

    print("── Generative GRUs ──")
    gru_pos, gru_neg = load_or_train_generative(
        Xd_tr, Y_tr, Xd_val, Y_val, n_dynamic, n_cont, device)
    print()

    all_results = []
    for fkey in formulas_to_run:
        if fkey not in FORMULA_REGISTRY:
            print(f"  ⚠ Unknown formula: {fkey}, skipping")
            continue
        finfo = FORMULA_REGISTRY[fkey]
        out_dir = os.path.join(OUTPUT_ROOT, fkey.lower().replace('.', ''))
        os.makedirs(out_dir, exist_ok=True)
        agg = run_formula(
            fkey, finfo, gru_pos, gru_neg,
            Xs_tr,  Xd_tr,  Y_tr,  len_tr,
            Xs_val, Xd_val, Y_val, len_val,
            Xs_te,  Xd_te,  Y_te,  len_te,
            n_static, device, out_dir)
        all_results.append(agg)

    if len(all_results) > 0:
        df = pd.DataFrame(all_results)
        df.to_csv(os.path.join(OUTPUT_ROOT, 'formula_comparison_table.csv'),
                  index=False)

        f0 = next((r for r in all_results if r['formula_key'] == 'F0'), None)
        baseline_auroc = f0['AUROC'] if f0 is not None else None

        plot_comparison(all_results, OUTPUT_ROOT, baseline_auroc=baseline_auroc)

        print(f"\n{'═'*82}")
        print(f"  RANKED RESULTS — Late-Gated ({ARCH.upper()}, hs={HIDDEN_SIZE})")
        print(f"{'═'*82}")
        print(f"  {'Formula':<25} {'AUROC':>8} {'±':>6}  "
              f"{'AUPRC':>8} {'±':>6}  {'Sens':>8} {'±':>6}  {'Δ vs F0':>9}")
        print(f"  {'-'*82}")
        for r in sorted(all_results, key=lambda x: x['AUROC'], reverse=True):
            delta = (r['AUROC'] - baseline_auroc) if baseline_auroc is not None else 0.0
            print(f"  {r['name']:<25} "
                  f"{r['AUROC']:>8.4f} {r['AUROC_std']:>6.4f}  "
                  f"{r['AUPRC']:>8.4f} {r['AUPRC_std']:>6.4f}  "
                  f"{r['Sensitivity']:>8.4f} {r['Sensitivity_std']:>6.4f}  "
                  f"{delta:>+9.4f}")

        best = max(all_results, key=lambda x: x['AUROC'])
        print(f"\n  ► Best by mean AUROC: {best['name']}  "
              f"(AUROC={best['AUROC']:.4f}±{best['AUROC_std']:.4f})")
        print(f"  ► Note: reported std is seed-to-seed; patient-level bootstrap SE")
        print(f"    (~0.010) is typically larger than the gaps you see here.")

    print(f"\n  All outputs → {OUTPUT_ROOT}/\n")


if __name__ == '__main__':
    main()