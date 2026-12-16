"""Attribution analysis of Late-Gated (10-seed ensemble, test set); figures are drawn by attribution_plot.py.

1. Integrated gradients (IG) of the output logit at each prediction month, jointly for both inputs.
   Longitudinal attributions are summed over all months up to the prediction.
   Nominal baseline predictors enter the model as integer codes, so they are not attributed and keep the
   patient's values; transplantation year is not attributed either.
   Reference: zero, i.e. the training mean for continuous inputs and absence (code 0) for binary and
   categorical inputs.
2. Share of each pathway: |g * longitudinal logit| / (|g * longitudinal logit| + |(1 - g) * baseline logit|).
3. Permutation importance: decrease in ensemble AUROC when a predictor is exchanged between patients,
   with a patient-clustered bootstrap 95% CI and a one-sided p-value, Holm-corrected within each family:
   both pathways, all baseline predictors, and the DYN_PERM_TOP_N longitudinal predictors with the
   largest attribution.
   A longitudinal predictor is replaced by the history of a random other test patient with at least as
   long a follow-up.

Outputs in OUT_DIR:
    window_level.npz          attributions and predictor values per patient-month
    dynamic_attribution.csv   longitudinal predictors: mean |IG| with 95% CI, signed mean, prevalence
    baseline_attribution.csv  baseline predictors: the same
    baseline_reference.csv    reference value of each attributed baseline predictor
    dynamic_by_month.csv      mean |IG| by month
    pathway_by_month.csv      pathway share and gate by month
    permutation_pathway.csv, permutation_baseline.csv, permutation_dynamic.csv, permutation_bootstrap.npz
    run_info.json             settings and checks

Run from fusion/ with USE_LLR = False (figure 6) and USE_LLR = True (log error-ratio figure).
"""

import json
import os
import time

import numpy as np
import pandas as pd
import torch

from fusion_config import TRAIN_CSV, TEST_CSV, SEEDS, OUT_GENERATIVE, STATIC_CAT, DYNAMIC_BINARY
from data import load_sequences
from models import LateGated
from io_utils import load_model, load_meta


# Settings
RUN_MODE = 'full'            # 'fast' to check the pipeline, 'full' for the manuscript
USE_LLR = False              # True: models trained with the log error-ratio

EXCLUDE_BASELINE = ['Transplantation year']
DO_PERMUTATION = True

CONFIG_NAME = 'Late-Gated'
ARCH, HIDDEN = 'gru', 64
CHECKPOINT_DIR = 'outputs_final/seq_llr_gru' if USE_LLR else 'outputs_final/seq_gru'
LLR_NAME = 'Log-error ratio'
OUTPUT_ROOT = 'outputs_final/attribution'
DEVICE = 'cpu'
SEED_BOOT = 20260526

#                        fast    full
PRESETS = {
    'n_steps':          (32,     64),     # IG integration steps
    'boot_reps':        (1000,   10000),  # bootstrap resamples
    'month_boot_reps':  (200,    2000),   # bootstrap resamples per month
    'n_pathway_sh':     (10,     100),    # shuffles per pathway
    'n_baseline_sh':    (20,     500),    # shuffles per baseline predictor
    'n_dynamic_sh':     (10,     50),     # shuffles per longitudinal predictor
}
DYN_PERM_TOP_N = 15          # longitudinal predictors with a permutation test
TEMPORAL_N = 10              # longitudinal predictors with per-month CIs
INTERNAL_BS = 1024           # IG batch size (memory only)

NOMINAL = {
    'Dialysis Type (Pre-Tx)', 'Donor Blood group', 'Donor Cause of death', 'Donor Sex',
    'Donor Type', 'Etiology', 'Nephrectomy', 'Patient Blood group', 'Patient Ethnicity',
    'Procedure provider', 'Re-transplant', 'Serology CMV', 'Serology EBV', 'Serology HCV',
    'Serology HIV', 'Serology HSV', 'Serology Toxoplasmosis', 'Serology VZV',
}

P = {k: v[0 if RUN_MODE == 'fast' else 1] for k, v in PRESETS.items()}
RUN_NAME = ('llr' if USE_LLR else 'nollr') + ('_fast' if RUN_MODE == 'fast' else '')
OUT_DIR = os.path.join(OUTPUT_ROOT, RUN_NAME)


# Data, models and reference

def add_llr(Xd, names, split):
    """Append the log error-ratio, as the model received it in training."""
    llr = torch.load(os.path.join(OUT_GENERATIVE, f'llr_{split}.pt')).float()
    if llr.dim() == 2:
        llr = llr.unsqueeze(-1)
    if llr.shape[:2] != Xd.shape[:2]:
        raise SystemExit(f"LLR shape {tuple(llr.shape)} does not match {split} data {tuple(Xd.shape)}")
    return torch.cat([Xd, llr], dim=-1), list(names) + [LLR_NAME]


def load_models(n_dyn, n_stat):
    """Load the Late-Gated model of every seed."""
    models = []
    for s in SEEDS:
        base = os.path.join(CHECKPOINT_DIR, 'saved_models', f'{CONFIG_NAME}_h{HIDDEN}_seed{s}')
        meta = load_meta(base + '.json')
        if bool(meta.get('use_llr', False)) != USE_LLR:
            raise SystemExit(f"checkpoint use_llr={meta.get('use_llr')} but USE_LLR={USE_LLR}")
        if meta.get('n_dynamic', n_dyn) != n_dyn:
            raise SystemExit(f"checkpoint n_dynamic={meta['n_dynamic']} but data has {n_dyn}")
        m = LateGated(n_dyn, n_stat, hidden_size=meta.get('hidden_size', HIDDEN), arch=meta.get('arch', ARCH))
        models.append(load_model(m, base + '.pt', device=DEVICE).eval())
    return models


def month_grid(ts_list, lengths):
    """Month of each patient-month (-1 for padding) and the mask of real patient-months."""
    ts = np.array(ts_list, dtype=float)
    real = np.arange(ts.shape[1])[None, :] < np.asarray(lengths)[:, None]
    scale = 30 if np.nanmax(np.abs(ts[real])) > 200 else 1
    month = np.full(ts.shape, -1, dtype=np.int64)
    month[real] = np.round(ts[real] / scale).astype(np.int64)
    return month, real


def baseline_reference(static_feat, report_idx, Xs_tr, cat_scaler, n_cat):
    """Reference value of each attributed baseline predictor in model-input space, and a table of them.

    Continuous predictors: 0 (training mean). Categorical predictors: code 0, or the mode if 0 does not occur.
    """
    ref = np.zeros(len(static_feat), np.float32)
    raw_cat = np.round(cat_scaler.inverse_transform(Xs_tr[:, :n_cat].numpy())) if n_cat else None
    rows = []
    for i in report_idx:
        f = static_feat[i]
        if i < n_cat:
            levels = np.unique(raw_cat[:, i])
            kind = 'binary' if len(levels) == 2 else f'categorical ({len(levels)} levels)'
            code = 0.0 if 0 in levels else float(pd.Series(raw_cat[:, i]).mode()[0])
            ref[i] = code * cat_scaler.scale_[i] + cat_scaler.min_[i]
            rows.append({'feature': f, 'kind': kind, 'levels': ' '.join(f'{v:g}' for v in levels),
                         'frac_missing_code': float((raw_cat[:, i] == -1).mean()), 'reference': f'code {code:g}'})
        else:
            rows.append({'feature': f, 'kind': 'continuous', 'levels': '', 'frac_missing_code': 0.0,
                         'reference': 'training mean'})
    return torch.tensor(ref, dtype=torch.float32), pd.DataFrame(rows)


# Integrated gradients of one model

def ig_one_model(model, Xd, Xs, Rd, rs, report_idx, blocks):
    """Return IG, gate and pathway share per patient-month, and the relative completeness error.

    blocks: (month index t, patient rows, first output row, last output row), one per month.
    """
    from captum.attr import IntegratedGradients
    Nw = blocks[-1][3]
    out = {'dyn': np.zeros((Nw, Xd.size(-1)), np.float32),
           'base': np.zeros((Nw, len(report_idx)), np.float32),
           'gate': np.zeros(Nw, np.float32), 'frac_dyn': np.zeros(Nw, np.float32)}
    err, gap = [], []
    ridx_t = torch.as_tensor(report_idx)
    f_last = lambda d, s: model(d, s)[:, -1]
    ig = IntegratedGradients(f_last)

    for t, rows, s0, s1 in blocks:
        r = torch.as_tensor(rows)
        xd = Xd[r, :t + 1].contiguous()                     # months up to the prediction
        bd = Rd[r, :t + 1].contiguous()
        xs = Xs[r].contiguous()
        bs = xs.clone()
        bs[:, ridx_t] = rs[ridx_t]                          # only attributed baseline inputs move

        (ad, as_), delta = ig.attribute((xd, xs), baselines=(bd, bs), n_steps=P['n_steps'],
                                        internal_batch_size=INTERNAL_BS, return_convergence_delta=True)
        with torch.no_grad():
            gap.append((f_last(xd, xs) - f_last(bd, bs)).abs().numpy())
        err.append(delta.abs().detach().numpy())

        out['dyn'][s0:s1] = ad.detach().sum(1).numpy()
        out['base'][s0:s1] = as_.detach()[:, ridx_t].numpy()

        with torch.no_grad():
            h, _ = model.rnn(xd)
            s = xs.unsqueeze(1).expand(-1, h.size(1), -1)
            g = model.gate(torch.cat([h, s], -1))[:, -1, 0]
            ld = model.head_dyn(h)[:, -1, 0]
            ls = model.head_stat(s)[:, -1, 0]
        cd, cs = (g * ld).abs(), ((1 - g) * ls).abs()
        out['gate'][s0:s1] = g.numpy()
        out['frac_dyn'][s0:s1] = (cd / (cd + cs + 1e-12)).numpy()
    return out, float(np.concatenate(err).mean() / (np.concatenate(gap).mean() + 1e-12))


# Patient-clustered bootstrap

def boot_weights(n_pat, reps, seed):
    """Number of times each patient is drawn, per bootstrap resample."""
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n_pat, n_pat), minlength=n_pat)
                     for _ in range(reps)]).astype(np.float32)


def clustered_mean_ci(A, inv, n_pat, W):
    """Mean of each column of A over patient-months, with a patient-clustered 95% CI."""
    A = np.asarray(A, np.float64).reshape(len(inv), -1)
    S = np.zeros((n_pat, A.shape[1]))
    np.add.at(S, inv, A)
    cnt = np.bincount(inv, minlength=n_pat).astype(np.float64)
    boot = (W @ S) / (W @ cnt)[:, None]
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return S.sum(0) / cnt.sum(), lo, hi


def holm(p):
    """Holm-adjusted p-values in the input order."""
    p = np.asarray(p, float)
    out = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(np.argsort(p)):
        run = max(run, (len(p) - r) * p[i])
        out[i] = min(1.0, run)
    return out


# Permutation importance

def auc(y, s):
    """Rank-based AUROC."""
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = np.empty(len(s))
    r[np.argsort(s)] = np.arange(1, len(s) + 1)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def predict(models, Xd, Xs, valid):
    """Ensemble probability of the labelled patient-months."""
    with torch.no_grad():
        return np.mean([torch.sigmoid(m(Xd, Xs)).numpy() for m in models], 0)[valid].astype(np.float32)


def donors_for(lengths, rng):
    """For each patient, a random other patient with at least as long a follow-up."""
    order = np.argsort(lengths, kind='stable')
    sl = lengths[order]
    d = np.arange(len(lengths))
    for i, L in enumerate(lengths):
        cand = order[np.searchsorted(sl, L):]
        cand = cand[cand != i]
        if cand.size:
            d[i] = rng.choice(cand)
    return d


def swap_history(Xd, lengths, donors, cols):
    """Replace the history of the given longitudinal inputs with that of the donor patients."""
    X = Xd.clone()
    keep = torch.arange(Xd.size(1))[None, :] < torch.as_tensor(lengths)[:, None]
    for c in cols:
        col = X[:, :, c]
        col[keep] = Xd[torch.as_tensor(donors), :, c][keep]
        X[:, :, c] = col
    return X


def predict_cached(models, cache, Xs, valid):
    """Same as predict(), reusing each model's GRU output when only the baseline input changes."""
    out = []
    with torch.no_grad():
        for m, h in zip(models, cache):
            s = Xs.unsqueeze(1).expand(-1, h.size(1), -1)
            g = m.gate(torch.cat([h, s], -1)).squeeze(-1)
            out.append(torch.sigmoid(g * m.head_dyn(h).squeeze(-1) + (1 - g) * m.head_stat(s).squeeze(-1)).numpy())
    return np.mean(out, 0)[valid].astype(np.float32)


def permutation_test(name, items, predict_shuffled, n_sh, valid, y, pat_windows, base_pred, rng):
    """Decrease in AUROC when each item is shuffled, with a bootstrap CI and Holm-adjusted p-values.

    predict_shuffled(item, rng) returns the ensemble predictions with that item shuffled.
    """
    t0 = time.time()
    pred = np.empty((len(items), n_sh, len(y)), np.float32)
    for r in range(n_sh):
        for j, it in enumerate(items):
            pred[j, r] = predict_shuffled(it, rng)
    base_auc = auc(y, base_pred)
    point = np.array([base_auc - np.mean([auc(y, pred[j, r]) for r in range(n_sh)]) for j in range(len(items))])
    boot = np.full((P['boot_reps'], len(items)), np.nan)
    brng = np.random.default_rng(SEED_BOOT)
    for b in range(P['boot_reps']):
        w = np.concatenate([pat_windows[k] for k in brng.integers(0, len(pat_windows), len(pat_windows))])
        ba = auc(y[w], base_pred[w])
        boot[b] = [ba - auc(y[w], pred[j, b % n_sh, w]) for j in range(len(items))]
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    p = (1 + np.sum(boot <= 0, axis=0)) / (1 + np.sum(np.isfinite(boot), axis=0))
    df = pd.DataFrame({'item': items, 'delta_auroc': point, 'ci_lo': lo, 'ci_hi': hi,
                       'p_one_sided': p, 'p_holm': holm(p)})
    df['significant'] = df['p_holm'] < 0.05
    print(f"  [perm] {name}: {len(items)} items x {n_sh} shuffles ({time.time() - t0:.0f}s)")
    return df.sort_values('delta_auroc', ascending=False).reset_index(drop=True), boot, base_auc


# Main

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"run: {RUN_NAME}  ->  {OUT_DIR}")
    torch.set_grad_enabled(True)

    # Data and models
    Xs_tr, Xd_tr, _, len_tr, scaler, static_feat, dyn_feat, _, _ = load_sequences(TRAIN_CSV)
    Xs, Xd, Y, lengths, _, _, _, pk, ts = load_sequences(TEST_CSV, scaler=scaler)
    if USE_LLR:
        Xd_tr, _ = add_llr(Xd_tr, dyn_feat, 'train')
        Xd, dyn_feat = add_llr(Xd, dyn_feat, 'test')
    lengths, len_tr = np.asarray(lengths), np.asarray(len_tr)
    models = load_models(Xd.size(-1), Xs.size(-1))

    n_cat = sum(f in STATIC_CAT for f in static_feat)
    report_idx = [i for i, f in enumerate(static_feat) if f not in NOMINAL and f not in EXCLUDE_BASELINE]
    base_feat = [static_feat[i] for i in report_idx]
    dyn_binary = np.array([f in DYNAMIC_BINARY for f in dyn_feat])

    # Reference
    month, real = month_grid(ts, lengths)
    Rd = torch.zeros_like(Xd)
    if USE_LLR:                                      # the log error-ratio is not standardized: training mean
        real_tr = torch.as_tensor(np.arange(Xd_tr.size(1))[None, :] < len_tr[:, None])
        Rd[:, :, -1:] = Xd_tr[real_tr][:, -1:].mean(0)
        Rd[~torch.as_tensor(real)] = 0.0
    rs, ref_table = baseline_reference(static_feat, report_idx, Xs_tr, scaler[1], n_cat)
    ref_table.to_csv(os.path.join(OUT_DIR, 'baseline_reference.csv'), index=False)

    # Prediction months, grouped by month index so that each block has one sequence length
    Ynp = Y.numpy()
    valid = (Ynp == 0) | (Ynp == 1)
    blocks, wp, wt, c = [], [], [], 0
    for t in range(valid.shape[1]):
        rows = np.where(valid[:, t])[0]
        if rows.size:
            blocks.append((t, rows, c, c + rows.size))
            wp += rows.tolist()
            wt += [t] * rows.size
            c += rows.size
    wp, wt = np.array(wp), np.array(wt)
    win_pk = np.array(pk)[wp, wt].astype(str)
    win_month = month[wp, wt]
    win_y = Ynp[wp, wt].astype(np.int8)
    _, inv = np.unique(win_pk, return_inverse=True)
    n_pat = inv.max() + 1
    print(f"  {len(wp)} patient-months, {n_pat} patients, {int(win_y.sum())} positive")

    # IG, averaged over the ensemble
    acc, errs = None, []
    for s, m in zip(SEEDS, models):
        t0 = time.time()
        o, e = ig_one_model(m, Xd, Xs, Rd, rs, report_idx, blocks)
        acc = o if acc is None else {k: acc[k] + o[k] for k in acc}
        errs.append(e)
        print(f"  IG seed {s}: {time.time() - t0:.0f}s (completeness error {100 * e:.2f}%)")
    ens = {k: v / len(models) for k, v in acc.items()}

    # Predictor values, for the colours of the figure
    Xn = Xd.numpy()
    val_current = Xn[wp, wt]
    val_histmean = (np.cumsum(Xn, 1) / np.arange(1, Xn.shape[1] + 1)[None, :, None])[wp, wt]
    val_base = Xs.numpy()[wp][:, report_idx]

    # Summaries
    W = boot_weights(n_pat, P['boot_reps'], SEED_BOOT)

    def summary(A, names, binary, values):
        mean, lo, hi = clustered_mean_ci(np.abs(A), inv, n_pat, W)
        df = pd.DataFrame({'feature': names, 'mean_abs_ig': mean, 'ci_lo': lo, 'ci_hi': hi,
                           'signed_mean_ig': A.mean(0),
                           'prevalence': np.where(binary, (values > 0.5).mean(0), np.nan)})
        df = df.sort_values('mean_abs_ig', ascending=False).reset_index(drop=True)
        df.insert(0, 'rank', np.arange(1, len(df) + 1))
        return df

    dyn_df = summary(ens['dyn'], dyn_feat, dyn_binary, val_current)
    dyn_df.to_csv(os.path.join(OUT_DIR, 'dynamic_attribution.csv'), index=False)
    base_binary = (ref_table['kind'] == 'binary').values
    base_df = summary(ens['base'], base_feat, base_binary, val_base).merge(
        ref_table[['feature', 'kind', 'reference']], on='feature')
    base_df.to_csv(os.path.join(OUT_DIR, 'baseline_attribution.csv'), index=False)

    # By month
    top = [dyn_feat.index(f) for f in dyn_df['feature'].head(TEMPORAL_N)]
    rows_m, rows_p = [], []
    for mo in np.unique(win_month):
        sel = win_month == mo
        _, iv = np.unique(win_pk[sel], return_inverse=True)
        Wm = boot_weights(iv.max() + 1, P['month_boot_reps'], SEED_BOOT + int(mo))
        absA = np.abs(ens['dyn'][sel])
        _, lo, hi = clustered_mean_ci(absA[:, top], iv, iv.max() + 1, Wm)
        ci = {j: (lo[k], hi[k]) for k, j in enumerate(top)}
        for j, f in enumerate(dyn_feat):
            lo_j, hi_j = ci.get(j, (np.nan, np.nan))
            rows_m.append({'feature': f, 'month': int(mo), 'mean_abs_ig': absA[:, j].mean(),
                           'ci_lo': lo_j, 'ci_hi': hi_j, 'n_patients': iv.max() + 1})
        sh, slo, shi = clustered_mean_ci(np.column_stack([ens['frac_dyn'][sel], ens['gate'][sel]]),
                                         iv, iv.max() + 1, Wm)
        rows_p.append({'month': int(mo), 'n_patients': iv.max() + 1,
                       'share_longitudinal': sh[0], 'share_lo': slo[0], 'share_hi': shi[0],
                       'gate': sh[1], 'gate_lo': slo[1], 'gate_hi': shi[1]})
    pd.DataFrame(rows_m).to_csv(os.path.join(OUT_DIR, 'dynamic_by_month.csv'), index=False)
    pd.DataFrame(rows_p).to_csv(os.path.join(OUT_DIR, 'pathway_by_month.csv'), index=False)

    np.savez_compressed(os.path.join(OUT_DIR, 'window_level.npz'),
                        ig_dynamic=ens['dyn'], ig_baseline=ens['base'],
                        val_current=val_current, val_histmean=val_histmean, val_baseline=val_base,
                        dynamic_feature=np.array(dyn_feat), dynamic_is_binary=dyn_binary,
                        baseline_feature=np.array(base_feat), baseline_is_binary=base_binary,
                        patientkey=win_pk, month=win_month, y_true=win_y,
                        gate=ens['gate'], frac_dyn=ens['frac_dyn'])

    info = {'run': RUN_NAME, 'run_mode': RUN_MODE, 'use_llr': USE_LLR, 'checkpoint_dir': CHECKPOINT_DIR,
            'seeds': list(SEEDS), 'excluded_baseline': EXCLUDE_BASELINE, 'n_baseline_reported': len(base_feat),
            'settings': P, 'n_patient_months': int(len(wp)), 'n_patients': int(n_pat),
            'n_positive': int(win_y.sum()),
            'ig_completeness_error_mean': float(np.mean(errs)),
            'share_longitudinal_overall': float(ens['frac_dyn'].mean()),
            'gate_overall': float(ens['gate'].mean())}

    # Permutation importance
    if DO_PERMUTATION:
        y = Ynp[valid].astype(np.int8)
        rows_v = np.where(valid)[0]
        _, starts = np.unique(rows_v, return_index=True)
        pat_windows = np.split(np.arange(len(y)), starts[1:])
        base_pred = predict(models, Xd, Xs, valid)
        rng = np.random.default_rng(SEED_BOOT)
        N = Xs.size(0)

        with torch.no_grad():
            cache = [m.rnn(Xd)[0] for m in models]       # unchanged when only the baseline input is shuffled

        def shuffled_pathway(it, rng):
            if it == 'Baseline pathway':
                return predict_cached(models, cache, Xs[torch.as_tensor(rng.permutation(N))], valid)
            Xd_sw = swap_history(Xd, lengths, donors_for(lengths, rng), range(Xd.size(-1)))
            return predict(models, Xd_sw, Xs, valid)

        def shuffled_baseline(f, rng):
            X = Xs.clone()
            j = static_feat.index(f)
            X[:, j] = Xs[torch.as_tensor(rng.permutation(N)), j]
            return predict_cached(models, cache, X, valid)

        def shuffled_dynamic(f, rng):
            Xd_sw = swap_history(Xd, lengths, donors_for(lengths, rng), [dyn_feat.index(f)])
            return predict(models, Xd_sw, Xs, valid)

        boots = {}
        for name, items, fn, n_sh in (
                ('pathway', ['Baseline pathway', 'Longitudinal pathway'], shuffled_pathway, P['n_pathway_sh']),
                ('baseline', list(static_feat), shuffled_baseline, P['n_baseline_sh']),
                ('dynamic', dyn_df['feature'].head(DYN_PERM_TOP_N).tolist(), shuffled_dynamic, P['n_dynamic_sh'])):
            df, boot, base_auc = permutation_test(name, items, fn, n_sh, valid, y, pat_windows, base_pred, rng)
            df.to_csv(os.path.join(OUT_DIR, f'permutation_{name}.csv'), index=False)
            boots[name] = boot
            boots[f'{name}_items'] = np.array(items)
        np.savez_compressed(os.path.join(OUT_DIR, 'permutation_bootstrap.npz'), **boots)
        info['test_auroc'] = float(base_auc)

    with open(os.path.join(OUT_DIR, 'run_info.json'), 'w') as fh:
        json.dump(info, fh, indent=2, default=float)
    print(f"done: {OUT_DIR}")


if __name__ == '__main__':
    main()