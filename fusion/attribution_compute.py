"""Attribution analysis of Late-Gated on the test set.

The 10-seed ensemble of Late-Gated (GRU, hidden size 64) is analysed; results are written to OUTPUT_DIR.
Longitudinal predictors are attributed by integrated gradients (Captum, 64 steps) on the output logit.
The baseline predictors are held fixed, so effects through the gate are included.
The reference input is zero: the training mean for continuous predictors and absence for binary predictors.
Attributions are summed over the time steps up to each prediction and averaged across seeds.
Baseline predictors are assessed by permutation importance: the decrease in test AUROC over 500 permutations across patients.
The share of each pathway is its absolute gate-weighted output divided by the sum for both pathways.
Confidence intervals use a patient-clustered bootstrap.
Set USE_LLR = True to analyse Late-Gated trained with the log error-ratio.

Figures are drawn by attribution_plot_4_panel.py from the saved files.
"""

import json
import os
import time

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

import numpy as np
import pandas as pd
import torch

from scipy.stats import spearmanr

from fusion_config import (
    TRAIN_CSV, TEST_CSV, SEEDS,
    STATIC_CAT, STATIC_CONT, DYNAMIC_CONT, DYNAMIC_BINARY,
    OUT_GENERATIVE,
)
from data import load_sequences
from models import LateGated
from io_utils import load_model, load_meta

CONFIG_NAME = 'Late-Gated'
ARCH = 'gru'
HIDDEN = 64
BOOT_SEED = 20260526

# Nominal static predictors: the IG sign and magnitude depend on the arbitrary code order.
NOMINAL_CATEGORICALS = {
    'Dialysis Type (Pre-Tx)',
    'Donor Blood group', 'Donor Cause of death', 'Donor Type', 'Etiology',
    'Nephrectomy', 'Patient Blood group', 'Patient Ethnicity', 'Procedure provider',
    'Serology CMV', 'Serology EBV', 'Serology HCV', 'Serology HIV',
    'Serology HSV', 'Serology Toxoplasmosis', 'Serology VZV',
}


# Settings
CKPT_STEM         = f'{CONFIG_NAME}_h{HIDDEN}'

USE_LLR           = False
LLR_DIR           = OUT_GENERATIVE
LLR_FEATURE_NAME  = 'Log-error ratio'
CHECKPOINT_DIR    = 'outputs_final/seq_llr_gru' if USE_LLR else 'outputs_final/seq_gru'

_SUFFIX           = '_llr' if USE_LLR else ''
OUTPUT_DIR        = f'outputs_final/attribution_results_compute_perm_500{_SUFFIX}'

N_STEPS           = 64  # integration steps
INTERNAL_BS       = 2048
BOOT_REPS         = 10000  # bootstrap resamples

# Permutation importance of the baseline predictors
DO_PERMUTATION    = True
N_PERM_SHUFFLES   = 500  # permutations per predictor
PERM_BOOT_REPS    = 10000  # bootstrap resamples for the CI
PERM_SEED         = 20260526

PAIR_MONITORED    = True
DO_EXPERT_CONTRIB = True  # pathway contributions (Figure 5C)
DO_BASELINE_CHECK = True  # sensitivity of static IG to the reference input
SAVE_WINDOW_LEVEL = True  # save per-patient-month attributions
TEMPORAL_TOP_N    = 10  # number of predictors with monthly CIs

QUICK             = False  # quick test run on a subset
DEVICE            = 'cpu'  # CPU for exact reproducibility

ENSEMBLE          = True  # True: 10-seed ensemble. False: SINGLE_SEED only.
SINGLE_SEED       = SEEDS[9]


def resolve_device(name):
    """Return the device, falling back to CPU if MPS is not available."""
    if name == 'mps' and not (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()):
        print("  MPS unavailable; using CPU.")
        return 'cpu'
    return name


# Helpers

def feature_kind(name):
    """Return the predictor type: continuous, binary, nominal or other categorical."""
    if name in STATIC_CONT or name in DYNAMIC_CONT:
        return 'continuous'
    if name in DYNAMIC_BINARY:
        return 'binary'
    if name in NOMINAL_CATEGORICALS:
        return 'nominal'
    return 'cat_binary_ordinal'


def detect_month_scale(ts_array, valid_mask):
    """Return 30 if time steps are in days and 1 if they are in months."""
    valid_ts = ts_array[valid_mask]
    if valid_ts.size == 0:
        return 1
    return 30 if np.nanmax(np.abs(valid_ts)) > 200 else 1


def maybe_concat_llr(Xd, dynamic_feat, split, use_llr):
    """Append the log error-ratio to the longitudinal predictors if use_llr is True."""
    if not use_llr:
        return Xd, dynamic_feat, 0
    path = os.path.join(LLR_DIR, f'llr_{split}.pt')
    llr = torch.load(path)
    if llr.dim() == 2:
        llr = llr.unsqueeze(-1)
    if llr.size(0) != Xd.size(0) or llr.size(1) != Xd.size(1):
        raise SystemExit(
            f"\nLLR shape mismatch for split '{split}': llr {tuple(llr.shape)} vs "
            f"dynamic {tuple(Xd.shape)}. Point LLR_DIR at the generative run for THESE CSVs.")
    n_llr = llr.size(-1)
    Xd = torch.cat([Xd, llr.float()], dim=-1)
    names = ([LLR_FEATURE_NAME] if n_llr == 1
             else [f'{LLR_FEATURE_NAME} {i}' for i in range(n_llr)])
    dynamic_feat = list(dynamic_feat) + names
    return Xd, dynamic_feat, n_llr


def llr_train_mean(n_llr):
    """Return the training mean of the log error-ratio."""
    llr = torch.load(os.path.join(LLR_DIR, 'llr_train.pt')).float()
    if llr.dim() == 2:
        llr = llr.unsqueeze(-1)
    return llr.reshape(-1, n_llr).mean(0)


# Model loading

def load_seed_model(seed, checkpoint_dir, n_dyn, n_stat, device):
    """Load the Late-Gated model of one seed."""
    base = os.path.join(checkpoint_dir, 'saved_models', f'{CKPT_STEM}_seed{seed}')
    meta = load_meta(base + '.json')
    assert meta['model_class'] == CONFIG_NAME, f"checkpoint is {meta['model_class']}, not {CONFIG_NAME}"
    hs = meta.get('hidden_size', HIDDEN)
    model = LateGated(n_dyn, n_stat, hidden_size=hs, arch=meta.get('arch', ARCH))
    model = load_model(model, base + '.pt', device=device)
    return model.to(device).eval()


# Reference inputs

def compute_static_baseline_codes(static_feat, Xs_np, cat_scaler, cat_cols):
    """Return the reference input of the static predictors in scaled model input space.

    Categorical predictors use the missing code (-1), or 0 for non-nominal predictors that are never missing.
    Continuous predictors use 0, the training mean.
    """
    cat_idx = [static_feat.index(c) for c in cat_cols]
    raw_all = np.round(cat_scaler.inverse_transform(Xs_np[:, cat_idx]))

    raw_baseline = np.full(len(cat_cols), -1.0)
    audit = []
    for j, f in enumerate(cat_cols):
        col = raw_all[:, j]
        never_missing = not np.any(col == -1)
        has_zero = np.any(col == 0)
        if (f not in NOMINAL_CATEGORICALS) and never_missing and has_zero:
            raw_baseline[j] = 0.0
            audit.append({
                'feature': f, 'baseline_flipped_to': 0,
                'frac_missing_-1': float(np.mean(col == -1)),
                'frac_zero': float(np.mean(col == 0)),
            })

    scaled = cat_scaler.transform(raw_baseline.reshape(1, -1))[0]
    codes = np.zeros(len(static_feat), dtype=np.float32)
    for j, i in enumerate(cat_idx):
        codes[i] = scaled[j]
    return codes, audit


def build_baselines(static_feat, dynamic_feat, n_llr, use_llr, device, static_codes=None):
    """Return the static reference input, a zero static input and the longitudinal reference input."""
    if static_codes is None:
        static_codes = np.zeros(len(static_feat), dtype=np.float32)
        for i, f in enumerate(static_feat):
            if f in STATIC_CAT:
                static_codes[i] = -1.0
    static_baseline = torch.tensor(static_codes.astype(np.float32), device=device)
    static_zeros = torch.zeros(len(static_feat), device=device)
    dyn_b = torch.zeros(len(dynamic_feat), device=device)
    if use_llr and n_llr > 0:
        dyn_b[-n_llr:] = llr_train_mean(n_llr).to(device)
    return static_baseline, static_zeros, dyn_b


# Integrated gradients

def gate_at(model, xd, xs):
    """Return the gate weight of the longitudinal pathway, shape (B, T)."""
    with torch.no_grad():
        h, _ = model.rnn(xd)
        s = xs.unsqueeze(1).expand(-1, h.size(1), -1)
        g = model.gate(torch.cat([h, s], dim=-1)).squeeze(-1)
    return g


def experts_at(model, xd, xs, check=False):
    """Return the gate weight and both pathway logits at the last time step.

    With check=True, verify that the combined logits equal the model output.
    """
    with torch.no_grad():
        h, _ = model.rnn(xd)
        s = xs.unsqueeze(1).expand(-1, h.size(1), -1)
        logit_d = model.head_dyn(h).squeeze(-1)
        logit_s = model.head_stat(s).squeeze(-1)
        g = model.gate(torch.cat([h, s], dim=-1)).squeeze(-1)
        if check:
            ref = model(xd, xs)
            assert torch.allclose(g * logit_d + (1 - g) * logit_s, ref, atol=1e-5), \
                "expert reconstruction mismatch: heads do not sum to forward()"
    return (g[:, -1].cpu().numpy(),
            logit_d[:, -1].cpu().numpy(),
            logit_s[:, -1].cpu().numpy())


def attribute_seed(model, Xd, Xs, blocks, static_baseline, dyn_baseline,
                   n_steps, internal_bs, device, collect_experts=False):
    """Return integrated gradients, gate weights, convergence deltas and pathway logits for one seed."""
    from captum.attr import IntegratedGradients
    Nw = blocks[-1][3]
    Ddyn, Dstat = Xd.size(-1), Xs.size(-1)
    dyn_signed = np.zeros((Nw, Ddyn), dtype=np.float32)
    stat_signed = np.zeros((Nw, Dstat), dtype=np.float32)
    gate = np.zeros(Nw, dtype=np.float32)
    logit_d_w = np.zeros(Nw, dtype=np.float32)
    logit_s_w = np.zeros(Nw, dtype=np.float32)
    comp = {'dyn_delta': [], 'dyn_range': [], 'stat_delta': [], 'stat_range': []}
    _checked = False

    for (t, rows, s0, s1) in blocks:
        ridx = torch.as_tensor(rows, device=device)
        xd = Xd.index_select(0, ridx)[:, :t + 1].contiguous()  # time steps up to t
        xs = Xs.index_select(0, ridx).contiguous()
        B = xd.size(0)

        def fwd_dyn(z, xs_fixed):
            return model(z, xs_fixed)[:, -1]
        ig = IntegratedGradients(fwd_dyn)
        base_d = dyn_baseline.view(1, 1, Ddyn).expand(B, t + 1, Ddyn).contiguous()
        attr_d, delta_d = ig.attribute(xd, base_d, additional_forward_args=(xs,),
                                       n_steps=n_steps, internal_batch_size=internal_bs,
                                       return_convergence_delta=True)
        dyn_signed[s0:s1] = attr_d.sum(dim=1).detach().cpu().numpy()  # sum over time steps

        def fwd_stat(z, xd_fixed):
            return model(xd_fixed, z)[:, -1]
        ig_s = IntegratedGradients(fwd_stat)
        base_s = static_baseline.view(1, Dstat).expand(B, Dstat).contiguous()
        attr_s, delta_s = ig_s.attribute(xs, base_s, additional_forward_args=(xd,),
                                         n_steps=n_steps, internal_batch_size=internal_bs,
                                         return_convergence_delta=True)
        stat_signed[s0:s1] = attr_s.detach().cpu().numpy()

        if collect_experts:
            g_w, ld_w, ls_w = experts_at(model, xd, xs, check=(not _checked))
            _checked = True
            gate[s0:s1] = g_w; logit_d_w[s0:s1] = ld_w; logit_s_w[s0:s1] = ls_w
        else:
            gate[s0:s1] = gate_at(model, xd, xs)[:, -1].cpu().numpy()

        with torch.no_grad():
            f_obs = model(xd, xs)[:, -1]
            f_bd = model(base_d, xs)[:, -1]
            f_bs = model(xd, base_s)[:, -1]
        comp['dyn_delta'].append(delta_d.abs().detach().cpu().numpy())
        comp['dyn_range'].append((f_obs - f_bd).abs().detach().cpu().numpy())
        comp['stat_delta'].append(delta_s.abs().detach().cpu().numpy())
        comp['stat_range'].append((f_obs - f_bs).abs().detach().cpu().numpy())

    return dyn_signed, stat_signed, gate, comp, logit_d_w, logit_s_w


def static_only_zeros_baseline(model, Xs, Xd, blocks, static_zeros, n_steps,
                               internal_bs, device):
    """Return the mean absolute static IG with an all-zero reference input."""
    from captum.attr import IntegratedGradients
    Nw = blocks[-1][3]
    Dstat = Xs.size(-1)
    out = np.zeros((Nw, Dstat), dtype=np.float32)
    for (t, rows, s0, s1) in blocks:
        ridx = torch.as_tensor(rows, device=device)
        xd = Xd.index_select(0, ridx)[:, :t + 1].contiguous()
        xs = Xs.index_select(0, ridx).contiguous()
        def fwd_stat(z, xd_fixed):
            return model(xd_fixed, z)[:, -1]
        ig_s = IntegratedGradients(fwd_stat)
        base = static_zeros.view(1, Dstat).expand(xs.size(0), Dstat).contiguous()
        attr, _ = ig_s.attribute(xs, base, additional_forward_args=(xd,),
                                 n_steps=n_steps, internal_batch_size=internal_bs,
                                 return_convergence_delta=True)
        out[s0:s1] = attr.detach().cpu().numpy()
    return np.abs(out).mean(0)


# Bootstrap and permutation importance

def _per_patient_sums(A, patient_inv, P):
    """Return per-patient sums and counts."""
    F_ = A.shape[1]
    S = np.zeros((P, F_), dtype=np.float64)
    cnt = np.zeros(P, dtype=np.float64)
    np.add.at(S, patient_inv, A)
    np.add.at(cnt, patient_inv, 1.0)
    return S, cnt


def cluster_bootstrap(A, patient_inv, P, reps, seed):
    """Return the mean over rows of A and its patient-clustered bootstrap 95% CI."""
    S, cnt = _per_patient_sums(A, patient_inv, P)
    point = S.sum(0) / cnt.sum()
    rng = np.random.default_rng(seed)
    boot = np.empty((reps, A.shape[1]), dtype=np.float64)
    for b in range(reps):
        idx = rng.integers(0, P, P)
        boot[b] = S[idx].sum(0) / cnt[idx].sum()
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return point, lo, hi


def fast_auc(y, s):
    """Return the AUROC from ranks; ties are not averaged."""
    n = y.shape[0]
    n_pos = int(y.sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    order = np.argsort(s, kind='quicksort')
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(1, n + 1)
    return (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def precompute_dynamic(models, Xd, device):
    """Return the GRU hidden states and longitudinal logits of each seed; they do not depend on static input."""
    cache = []
    Xd = Xd.to(device)
    for m in models:
        with torch.no_grad():
            h, _ = m.rnn(Xd)
            logit_d = m.head_dyn(h).squeeze(-1)
        cache.append((h, logit_d))
    return cache


def ensemble_prob_from_static(models, cache, Xs, device):
    """Return the ensemble probability for a given static input.

    The baseline pathway and the gate are recomputed, so effects through both are included.
    """
    Xs = Xs.to(device)
    probs = None
    for m, (h, logit_d) in zip(models, cache):
        with torch.no_grad():
            s = Xs.unsqueeze(1).expand(-1, h.size(1), -1)
            logit_s = m.head_stat(s).squeeze(-1)
            g = m.gate(torch.cat([h, s], dim=-1)).squeeze(-1)
            p = torch.sigmoid(g * logit_d + (1 - g) * logit_s).cpu().numpy()
        probs = p if probs is None else probs + p
    return probs / len(models)


def permutation_importance_static(models, Xd, Xs, Y_np, valid_mask, static_feat,
                                  n_shuffles, perm_seed, boot_reps, boot_seed, device):
    """Return the permutation importance of each static predictor with a patient-clustered CI.

    Importance is the mean decrease in ensemble AUROC over n_shuffles permutations across patients.
    The CI resamples patients and reuses the permutations in turn.
    """
    cache = precompute_dynamic(models, Xd, device)
    Xs_np = Xs.cpu().numpy()
    N = Xs_np.shape[0]

    rows_idx, _ = np.where(valid_mask)
    y_valid = Y_np[valid_mask].astype(np.int8)
    Nv = y_valid.size

    base_pred = ensemble_prob_from_static(models, cache, Xs, device)[valid_mask].astype(np.float32)
    base_auroc = float(fast_auc(y_valid, base_pred))

    uniq_p, starts = np.unique(rows_idx, return_index=True)
    patient_windows = np.split(np.arange(Nv), starts[1:])
    P = len(uniq_p)

    n_static = len(static_feat)
    print(f"  generating {n_static} x {n_shuffles} permuted prediction vectors ...")
    rng = np.random.default_rng(perm_seed)
    perm_pred = np.empty((n_static, n_shuffles, Nv), dtype=np.float32)
    drops_point = np.zeros(n_static, dtype=np.float64)
    for j in range(n_static):
        aucs = np.empty(n_shuffles)
        for r in range(n_shuffles):
            permX = Xs_np.copy()
            permX[:, j] = permX[rng.permutation(N), j]  # permute across patients
            pv = ensemble_prob_from_static(
                models, cache, torch.tensor(permX, dtype=torch.float32), device)[valid_mask]
            perm_pred[j, r] = pv.astype(np.float32)
            aucs[r] = fast_auc(y_valid, perm_pred[j, r])
        drops_point[j] = base_auroc - float(aucs.mean())

    print(f"  patient-clustered bootstrap CI: {boot_reps} resamples (slow step) ...")
    brng = np.random.default_rng(boot_seed)
    drop_boot = np.full((boot_reps, n_static), np.nan, dtype=np.float64)
    base_boot = np.full(boot_reps, np.nan, dtype=np.float64)
    for b in range(boot_reps):
        pick = brng.integers(0, P, P)
        widx = np.concatenate([patient_windows[k] for k in pick])
        yy = y_valid[widx]
        if yy.min() == yy.max():
            continue
        ba = fast_auc(yy, base_pred[widx])
        base_boot[b] = ba
        sh = b % n_shuffles
        for j in range(n_static):
            drop_boot[b, j] = ba - fast_auc(yy, perm_pred[j, sh, widx])

    base_lo, base_hi = np.nanpercentile(base_boot, [2.5, 97.5])
    out = {}
    for j, f in enumerate(static_feat):
        lo, hi = np.nanpercentile(drop_boot[:, j], [2.5, 97.5])
        out[f] = {'perm_importance': float(drops_point[j]),
                  'perm_ci_lo': float(lo), 'perm_ci_hi': float(hi),
                  'perm_sd': float(np.nanstd(drop_boot[:, j], ddof=1))}
    return base_auroc, float(base_lo), float(base_hi), out


# Pathway contributions

def dynamic_contribution_fraction(g, logit_d, logit_s, eps=1e-12):
    """Return the longitudinal share |g*logit_d| / (|g*logit_d| + |(1-g)*logit_s|) and sign agreement."""
    cd = np.abs(g * logit_d)
    cs = np.abs((1.0 - g) * logit_s)
    frac = cd / (cd + cs + eps)
    agree = (np.sign(g * logit_d) == np.sign((1.0 - g) * logit_s)).astype(np.float32)
    return frac, agree


# Main

def run_attribution():
    """Run all analyses and save the results."""
    global OUTPUT_DIR
    if not ENSEMBLE:
        OUTPUT_DIR = f'{OUTPUT_DIR}_seed{SINGLE_SEED}_singleseed'
    device = resolve_device(DEVICE)
    print(f"attribution device: {device}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("== LOAD test data ==")
    _, _, _, _, scaler, static_feat, dynamic_feat, _, _ = load_sequences(TRAIN_CSV)
    cat_scaler = scaler[1]
    cat_cols = [c for c in STATIC_CAT if c in static_feat]
    Xs_te, Xd_te, Y_te, _, _, _, _, pk_te, ts_te = load_sequences(TEST_CSV, scaler=scaler)
    Xd_te, dynamic_feat, n_llr = maybe_concat_llr(Xd_te, dynamic_feat, 'test', USE_LLR)
    n_dyn, n_stat = Xd_te.size(-1), Xs_te.size(-1)
    Xd_te, Xs_te = Xd_te.to(device), Xs_te.to(device)

    if not ENSEMBLE:
        if SINGLE_SEED not in SEEDS:
            raise SystemExit(f"SINGLE_SEED={SINGLE_SEED} not in SEEDS={list(SEEDS)}")
        seeds = [SINGLE_SEED]
    elif QUICK:
        seeds = SEEDS[:2]
    else:
        seeds = SEEDS
    boot_reps = 200 if QUICK else BOOT_REPS
    perm_boot = 200 if QUICK else PERM_BOOT_REPS
    n_shuffles = 5 if QUICK else N_PERM_SHUFFLES

    _base = os.path.join(CHECKPOINT_DIR, 'saved_models', f'{CKPT_STEM}_seed{seeds[0]}')
    _meta = load_meta(_base + '.json')
    print(f"  checkpoint: use_llr={_meta.get('use_llr')}, n_dynamic={_meta.get('n_dynamic')}, "
          f"n_static={_meta.get('n_static')}, hidden={_meta.get('hidden_size')}")
    print(f"  data prep : USE_LLR={USE_LLR}, n_dynamic={n_dyn}, n_static={n_stat}")
    if _meta.get('n_dynamic') is not None and _meta['n_dynamic'] != n_dyn:
        raise SystemExit(
            f"\nn_dynamic mismatch: checkpoint expects {_meta['n_dynamic']}, data produced {n_dyn}.")

    Y_np = Y_te.numpy()
    valid_mask = (Y_np == 0) | (Y_np == 1)  # excludes padded (-1) and censored (-100) time steps
    ts_arr = np.array(ts_te); pk_arr = np.array(pk_te)
    scale = detect_month_scale(ts_arr, valid_mask)
    month_arr = np.round(ts_arr / scale).astype(int)

    # Patient-months grouped by time step
    cols = [t for t in range(valid_mask.shape[1]) if valid_mask[:, t].any()]
    if QUICK:
        cols = cols[:6]
    blocks, win_patient, win_t = [], [], []
    cursor = 0
    for t in cols:
        rows = np.where(valid_mask[:, t])[0]
        if QUICK:
            rows = rows[:64]
        blocks.append((t, rows, cursor, cursor + len(rows)))
        win_patient.extend(rows.tolist()); win_t.extend([t] * len(rows))
        cursor += len(rows)
    win_patient = np.array(win_patient); win_t = np.array(win_t)
    Nw = cursor
    win_month = month_arr[win_patient, win_t]
    win_pk = pk_arr[win_patient, win_t]
    win_y = Y_np[win_patient, win_t].astype(int)
    n_pos = int((win_y == 1).sum())
    print(f"  {Nw} valid windows | {len(np.unique(win_pk))} patients | {n_pos} positive")

    feat_all = list(dynamic_feat) + list(static_feat)
    modality = ['dynamic'] * n_dyn + ['static'] * n_stat
    kinds = [feature_kind(f) for f in feat_all]

    # Reference input of the static predictors
    Xs_te_np = Xs_te.cpu().numpy()
    static_codes, baseline_audit = compute_static_baseline_codes(static_feat, Xs_te_np, cat_scaler, cat_cols)
    if baseline_audit:
        print("  item4 baseline flipped to 0 for:", ", ".join(a['feature'] for a in baseline_audit))
        pd.DataFrame(baseline_audit).to_csv(
            os.path.join(OUTPUT_DIR, 'baseline_flip_audit.csv'), index=False)
    else:
        print("  item4: no static baseline flips (all cats keep -1)")

    # Integrated gradients per seed, averaged across seeds
    dyn_sum = np.zeros((Nw, n_dyn), dtype=np.float64)
    stat_sum = np.zeros((Nw, n_stat), dtype=np.float64)
    gate_sum = np.zeros(Nw, dtype=np.float64)
    ld_sum = np.zeros(Nw, dtype=np.float64)
    ls_sum = np.zeros(Nw, dtype=np.float64)
    stat_signed_seed0 = None
    seed_mean_abs = []
    comp_acc = {'dyn_delta': [], 'dyn_range': [], 'stat_delta': [], 'stat_range': []}
    static_b, static_zeros, dyn_b = build_baselines(
        static_feat, dynamic_feat, n_llr, USE_LLR, device, static_codes=static_codes)

    print("== per-seed Integrated Gradients ==")
    models = [load_seed_model(seed, CHECKPOINT_DIR, n_dyn, n_stat, device) for seed in seeds]
    for si, (seed, model) in enumerate(zip(seeds, models)):
        t0 = time.time()
        d_sig, s_sig, g, comp, ld_w, ls_w = attribute_seed(
            model, Xd_te, Xs_te, blocks, static_b, dyn_b, N_STEPS, INTERNAL_BS, device,
            collect_experts=DO_EXPERT_CONTRIB)
        dyn_sum += d_sig; stat_sum += s_sig; gate_sum += g
        ld_sum += ld_w; ls_sum += ls_w
        if si == 0:
            stat_signed_seed0 = s_sig.copy()
        for k in comp_acc:
            comp_acc[k].append(np.concatenate(comp[k]))
        seed_mean_abs.append(np.abs(np.concatenate([d_sig, s_sig], axis=1)).mean(0))
        print(f"  seed {seed} done ({time.time()-t0:.0f}s)")

    n_seed = len(seeds)
    dyn_ens = (dyn_sum / n_seed).astype(np.float32)
    stat_ens = (stat_sum / n_seed).astype(np.float32)
    gate_ens = (gate_sum / n_seed).astype(np.float32)
    ld_ens = (ld_sum / n_seed).astype(np.float32)
    ls_ens = (ls_sum / n_seed).astype(np.float32)
    sig_ens = np.concatenate([dyn_ens, stat_ens], axis=1)
    abs_ens = np.abs(sig_ens)

    uniq_pk, pk_inv = np.unique(win_pk, return_inverse=True)
    P = len(uniq_pk)

    # Mean absolute attribution per predictor with bootstrap CI
    mean_abs, lo, hi = cluster_bootstrap(abs_ens, pk_inv, P, boot_reps, BOOT_SEED)
    signed_mean = sig_ens.mean(0)

    is_nominal = [k == 'nominal' for k in kinds]
    magnitude_interpretable = [not nm for nm in is_nominal]
    direction_interpretable = [not nm for nm in is_nominal]

    per_feat = pd.DataFrame({
        'feature': feat_all, 'modality': modality, 'feature_kind': kinds,
        'mean_abs_ig': mean_abs, 'ci_lo': lo, 'ci_hi': hi, 'signed_mean_ig': signed_mean,
        'magnitude_interpretable': magnitude_interpretable,
        'direction_interpretable': direction_interpretable,
    })

    # Permutation importance of the baseline predictors
    base_auroc = base_lo = base_hi = None
    if DO_PERMUTATION:
        print("== static permutation importance (with patient-clustered bootstrap CI) ==")
        t0 = time.time()
        base_auroc, base_lo, base_hi, perm = permutation_importance_static(
            models, Xd_te, Xs_te, Y_np, valid_mask, static_feat,
            n_shuffles, PERM_SEED, perm_boot, BOOT_SEED, device)
        print(f"  base ensemble AUROC={base_auroc:.4f} "
              f"[{base_lo:.4f}, {base_hi:.4f}]  ({time.time()-t0:.0f}s)")
        for col in ['perm_importance', 'perm_ci_lo', 'perm_ci_hi', 'perm_sd']:
            per_feat[col] = per_feat['feature'].map(lambda f: perm.get(f, {}).get(col, np.nan))
    else:
        for col in ['perm_importance', 'perm_ci_lo', 'perm_ci_hi', 'perm_sd']:
            per_feat[col] = np.nan

    # Ranks within each predictor type
    dyn_m = per_feat['modality'] == 'dynamic'
    stat_m = per_feat['modality'] == 'static'
    per_feat['rank_dynamic_ig'] = np.nan
    per_feat['rank_static_ig'] = np.nan
    per_feat['rank_static_perm'] = np.nan
    per_feat.loc[dyn_m, 'rank_dynamic_ig'] = per_feat.loc[dyn_m, 'mean_abs_ig'].rank(ascending=False, method='first')
    per_feat.loc[stat_m, 'rank_static_ig'] = per_feat.loc[stat_m, 'mean_abs_ig'].rank(ascending=False, method='first')
    per_feat.loc[stat_m, 'rank_static_perm'] = per_feat.loc[stat_m, 'perm_importance'].rank(ascending=False, method='first')

    per_feat = per_feat.sort_values(['modality', 'mean_abs_ig'], ascending=[True, False]).reset_index(drop=True)
    per_feat.to_csv(os.path.join(OUTPUT_DIR, 'attribution_per_feature.csv'), index=False)

    # Combined attribution of each value and its monitoring indicator
    if PAIR_MONITORED:
        pairs = []
        for f in dynamic_feat:
            if f.endswith('_monitored'):
                base = f[:-len('_monitored')]
                cand = [v for v in dynamic_feat if v != f and v.startswith(base)]
                if cand:
                    pairs.append((f, cand[0]))
        if pairs:
            fidx = {f: i for i, f in enumerate(feat_all)}
            prows = []
            for flag, val in pairs:
                jf, jv = fidx[flag], fidx[val]
                combined = (abs_ens[:, jf] + abs_ens[:, jv])[:, None]
                pt, l, h = cluster_bootstrap(combined, pk_inv, P, boot_reps, BOOT_SEED)
                prows.append({
                    'pair_base': flag[:-len('_monitored')],
                    'flag_feature': flag, 'value_feature': val,
                    'combined_mean_abs_ig': float(pt[0]),
                    'combined_ci_lo': float(l[0]), 'combined_ci_hi': float(h[0]),
                    'flag_mean_abs_ig': float(np.abs(sig_ens[:, jf]).mean()),
                    'value_mean_abs_ig': float(np.abs(sig_ens[:, jv]).mean()),
                    'flag_signed_ig': float(sig_ens[:, jf].mean()),
                    'value_signed_ig': float(sig_ens[:, jv].mean()),
                })
            pd.DataFrame(prows).to_csv(
                os.path.join(OUTPUT_DIR, 'attribution_paired_monitored.csv'), index=False)
            print(f"  paired {len(prows)} monitored/value feature pair(s)")

    # Attribution by month (Figure 5B)
    months = np.unique(win_month)
    top_dyn = (per_feat[per_feat['modality'] == 'dynamic']
               .sort_values('mean_abs_ig', ascending=False)['feature'].head(TEMPORAL_TOP_N).tolist())
    rows_m = []
    for j, f in enumerate(dynamic_feat):
        col = abs_ens[:, j]
        for mo in months:
            sel = win_month == mo
            if sel.sum() == 0:
                continue
            n_pat = int(len(np.unique(win_pk[sel])))
            rec = {'feature': f, 'month': int(mo), 'mean_abs_ig': float(col[sel].mean()),
                   'n_windows': int(sel.sum()), 'n_patients': n_pat,
                   'ci_lo': np.nan, 'ci_hi': np.nan}
            if f in top_dyn:
                A = col[sel][:, None]
                pinv = np.unique(win_pk[sel], return_inverse=True)[1]
                pt, l, h = cluster_bootstrap(A, pinv, pinv.max() + 1, min(boot_reps, 2000), BOOT_SEED)
                rec['ci_lo'], rec['ci_hi'] = float(l[0]), float(h[0])
            rows_m.append(rec)
    pd.DataFrame(rows_m).to_csv(
        os.path.join(OUTPUT_DIR, 'attribution_dynamic_by_month.csv'), index=False)

    # Gate weight by month
    pd.DataFrame({'patientkey': win_pk, 'month': win_month, 'gate': gate_ens, 'y_true': win_y}
                 ).to_csv(os.path.join(OUTPUT_DIR, 'gate_by_patient_month.csv'), index=False)
    gm_rows = []
    for mo in months:
        sel = win_month == mo
        A = gate_ens[sel][:, None]
        pinv = np.unique(win_pk[sel], return_inverse=True)[1]
        pt, l, h = cluster_bootstrap(A, pinv, pinv.max() + 1, min(boot_reps, 2000), BOOT_SEED)
        gm_rows.append({'month': int(mo), 'gate_mean': float(pt[0]),
                        'gate_lo': float(l[0]), 'gate_hi': float(h[0]),
                        'n_windows': int(sel.sum()),
                        'n_patients': int(len(np.unique(win_pk[sel])))})
    pd.DataFrame(gm_rows).to_csv(os.path.join(OUTPUT_DIR, 'gate_by_month.csv'), index=False)

    # Pathway contributions by month (Figure 5C)
    if DO_EXPERT_CONTRIB:
        dyn_frac, expert_agree = dynamic_contribution_fraction(gate_ens, ld_ens, ls_ens)
        pd.DataFrame({
            'patientkey': win_pk, 'month': win_month, 'y_true': win_y,
            'gate': gate_ens, 'logit_dynamic': ld_ens, 'logit_static': ls_ens,
            'dyn_contribution_frac': dyn_frac, 'expert_agree': expert_agree,
        }).to_csv(os.path.join(OUTPUT_DIR, 'expert_contribution_by_patient_month.csv'), index=False)
        cm_rows = []
        for mo in months:
            sel = win_month == mo
            A = dyn_frac[sel][:, None]
            pinv = np.unique(win_pk[sel], return_inverse=True)[1]
            pt, l, h = cluster_bootstrap(A, pinv, pinv.max() + 1, min(boot_reps, 2000), BOOT_SEED)
            cm_rows.append({'month': int(mo), 'dyn_frac_mean': float(pt[0]),
                            'dyn_frac_lo': float(l[0]), 'dyn_frac_hi': float(h[0]),
                            'expert_agree_rate': float(expert_agree[sel].mean()),
                            'n_windows': int(sel.sum()),
                            'n_patients': int(len(np.unique(win_pk[sel])))})
        pd.DataFrame(cm_rows).to_csv(
            os.path.join(OUTPUT_DIR, 'expert_contribution_by_month.csv'), index=False)

    # Agreement across seeds
    seed_mean_abs = np.array(seed_mean_abs)
    pd.DataFrame({'feature': feat_all, 'modality': modality,
                  'mean_abs_ig_mean': seed_mean_abs.mean(0),
                  'mean_abs_ig_sd_across_seeds': seed_mean_abs.std(0)}
                 ).to_csv(os.path.join(OUTPUT_DIR, 'seed_stability.csv'), index=False)
    rhos = [spearmanr(seed_mean_abs[a], seed_mean_abs[b]).correlation
            for a in range(n_seed) for b in range(a + 1, n_seed)]
    mean_pairwise_rho = float(np.mean(rhos)) if rhos else float('nan')

    # Sensitivity of static IG to the reference input (first seed)
    base_rho = None
    if DO_BASELINE_CHECK:
        zeros_static_abs = static_only_zeros_baseline(
            models[0], Xs_te, Xd_te, blocks, static_zeros, N_STEPS, INTERNAL_BS, device)
        primary_static_abs = np.abs(stat_signed_seed0).mean(0)
        base_rho = float(spearmanr(primary_static_abs, zeros_static_abs).correlation)
        pd.DataFrame({'feature': static_feat,
                      'mean_abs_ig_primary(seed0, chosen baseline)': primary_static_abs,
                      'mean_abs_ig_zeros_baseline(seed0)': zeros_static_abs}).to_csv(
            os.path.join(OUTPUT_DIR, 'baseline_sensitivity.csv'), index=False)

    # Per-patient-month attributions (Figure 5A)
    if SAVE_WINDOW_LEVEL:
        Xd_full = Xd_te.cpu().numpy()
        Xs_full = Xs_te.cpu().numpy()
        feat_value = np.concatenate(
            [Xd_full[win_patient, win_t, :], Xs_full[win_patient, :]], axis=1).astype(np.float32)
        np.savez_compressed(
            os.path.join(OUTPUT_DIR, 'attribution_window_level.npz'),
            signed_ig=sig_ens.astype(np.float32),
            feat_value=feat_value,
            patientkey=np.asarray(win_pk).astype(str),
            month=win_month.astype(np.int32),
            timestep=win_t.astype(np.int32),
            y_true=win_y.astype(np.int8),
            gate=gate_ens.astype(np.float32),
            logit_dynamic=ld_ens.astype(np.float32),
            logit_static=ls_ens.astype(np.float32),
            feature=np.array(feat_all),
            modality=np.array(modality),
            feature_kind=np.array(kinds),
            magnitude_interpretable=np.array(magnitude_interpretable),
            direction_interpretable=np.array(direction_interpretable),
        )
        print("  saved attribution_window_level.npz "
              f"(signed_ig {sig_ens.shape}, feat_value {feat_value.shape})")

    # Diagnostics
    def frac(delta, rng):
        d = np.concatenate(delta); r = np.concatenate(rng)
        return float(np.mean(d) / (np.mean(r) + 1e-12))
    diag = {
        'model': CONFIG_NAME, 'arch': ARCH, 'hidden_size': HIDDEN,
        'use_llr': bool(USE_LLR), 'n_steps': N_STEPS, 'seeds': list(seeds),
        'n_windows': int(Nw), 'n_patients': int(P), 'n_positive': int(n_pos),
        'completeness_delta_frac_dynamic': frac(comp_acc['dyn_delta'], comp_acc['dyn_range']),
        'completeness_delta_frac_static': frac(comp_acc['stat_delta'], comp_acc['stat_range']),
        'baseline_sensitivity_spearman_static': base_rho,
        'seed_stability_mean_pairwise_spearman': mean_pairwise_rho,
        'bootstrap_reps': boot_reps,
        'perm_n_shuffles': n_shuffles, 'perm_boot_reps': perm_boot,
        'bootstrap_seed': BOOT_SEED,
        'permutation_base_auroc': base_auroc,
        'permutation_base_auroc_lo': base_lo,
        'permutation_base_auroc_hi': base_hi,
        'gate_mean_overall': float(gate_ens.mean()),
        'gate_mean_pos': float(gate_ens[win_y == 1].mean()),
        'gate_mean_neg': float(gate_ens[win_y == 0].mean()),
    }
    if DO_EXPERT_CONTRIB:
        diag['dyn_contribution_frac_overall'] = float(
            dynamic_contribution_fraction(gate_ens, ld_ens, ls_ens)[0].mean())
    with open(os.path.join(OUTPUT_DIR, 'diagnostics.json'), 'w') as f:
        json.dump(diag, f, indent=2)
    print("  diagnostics:", json.dumps(diag, indent=2))
    print(f"\n== compute outputs in {OUTPUT_DIR} (no figures; run the plotting script next) ==")


if __name__ == '__main__':
    run_attribution()