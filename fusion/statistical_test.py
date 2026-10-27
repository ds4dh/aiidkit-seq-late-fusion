"""Discrimination statistics on the test set.

Predictions are averaged across the ten seeds before any test.
Confidence intervals use a patient-clustered percentile bootstrap with 10,000 resamples.
All patient-months of a resampled patient are kept together.
Point estimates are computed on the full test set, not as bootstrap means.
Thresholds are selected on the validation set.
Models are compared with a paired bootstrap that uses the same resampled patients for both models.

Family A compares Late-Gated with six models.
The comparison with Concat-seq (GRU-Naïve) was specified in advance as the primary comparison.
The five other comparisons are Holm-corrected for AUROC and for specificity at sensitivity >= 0.80.
Family B compares each recurrent model with and without the log error-ratio (LLR), without correction.
DeLong and patient-clustered McNemar tests are computed for reference.

Outputs in OUTPUT_DIR: all_models_descriptive.csv, paired_tests_main.csv, paired_tests_llr_ablation.csv.
Usage: set the paths in main() and run.
"""

import os
import glob
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from scipy.stats import norm
import warnings
warnings.filterwarnings('ignore')


ALPHA = 0.05


# Loading

def load_and_average(predictions_dir, prefix, split):
    """Return the mean predicted probability across seeds per patient-month, and the number of seeds."""
    if split == 'test':
        pattern = os.path.join(predictions_dir, f'{prefix}_seed*.csv')
        files = [f for f in glob.glob(pattern) if not f.endswith('_val.csv')]
    else:
        pattern = os.path.join(predictions_dir, f'{prefix}_seed*_val.csv')
        files = glob.glob(pattern)
    files = sorted(files)
    if not files:
        raise FileNotFoundError(
            f"No {split} files for prefix '{prefix}' in {predictions_dir}")

    dfs = [pd.read_csv(f)[['patientkey', 'time_step', 'y_true', 'y_prob']]
           for f in files]
    all_df = pd.concat(dfs, ignore_index=True)
    avg = (all_df.groupby(['patientkey', 'time_step'], sort=False)
                 .agg(y_true=('y_true', 'first'),
                      y_prob=('y_prob', 'mean'))
                 .reset_index())
    avg = avg[avg['y_true'].isin([0, 1])].dropna(subset=['y_prob'])
    return avg.reset_index(drop=True), len(files)


# Thresholds and metrics

def find_threshold_spec90(y_true, probs, min_specificity=0.90):
    fpr, tpr, thr = roc_curve(y_true, probs)
    spec = 1 - fpr
    mask = spec >= min_specificity
    if not mask.any():
        return float(thr[np.argmin(np.abs(spec - min_specificity))])
    return float(thr[mask][np.argmax(tpr[mask])])


def find_threshold_sens80(y_true, probs, min_sensitivity=0.80):
    fpr, tpr, thr = roc_curve(y_true, probs)
    mask = tpr >= min_sensitivity
    if not mask.any():
        return float(thr[np.argmin(np.abs(tpr - min_sensitivity))])
    return float(thr[mask][np.argmax((1 - fpr)[mask])])


def sens_at_threshold(y_true, probs, thr):
    pos = y_true == 1
    if pos.sum() == 0:
        return np.nan
    return float(((probs >= thr) & pos).sum() / pos.sum())


def spec_at_threshold(y_true, probs, thr):
    neg = y_true == 0
    if neg.sum() == 0:
        return np.nan
    return float(((probs < thr) & neg).sum() / neg.sum())


# Per-model confidence intervals

def _patient_index_map(pats):
    uniq = np.unique(pats)
    return uniq, {pp: np.where(pats == pp)[0] for pp in uniq}


def bootstrap_ci_single_model(df, thr90, thr80, n_bootstrap=10000, seed=20260526):
    """Return point estimates and 95% CIs of AUROC, AUPRC, sensitivity at specificity 0.90,
    and specificity and sensitivity at the sensitivity >= 0.80 threshold."""
    y = df['y_true'].values.astype(int)
    p = df['y_prob'].values.astype(float)
    uniq, pat2idx = _patient_index_map(df['patientkey'].values)
    n_pats = len(uniq)

    point = {'auroc': roc_auc_score(y, p),
             'auprc': average_precision_score(y, p),
             'sens_at_spec90': sens_at_threshold(y, p, thr90),
             'spec_at_sens80': spec_at_threshold(y, p, thr80),
             'realized_sens80': sens_at_threshold(y, p, thr80)}

    rng = np.random.RandomState(seed)
    A, P, S, SP, SE = [np.empty(n_bootstrap) for _ in range(5)]
    for b in range(n_bootstrap):
        samp = uniq[rng.randint(0, n_pats, size=n_pats)]
        idx = np.concatenate([pat2idx[pp] for pp in samp])
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            A[b] = P[b] = S[b] = SP[b] = SE[b] = np.nan
            continue
        A[b]  = roc_auc_score(yb, p[idx])
        P[b]  = average_precision_score(yb, p[idx])
        S[b]  = sens_at_threshold(yb, p[idx], thr90)
        SP[b] = spec_at_threshold(yb, p[idx], thr80)
        SE[b] = sens_at_threshold(yb, p[idx], thr80)

    def ci(arr):
        arr = arr[~np.isnan(arr)]
        return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))

    a_lo, a_hi = ci(A); p_lo, p_hi = ci(P); s_lo, s_hi = ci(S)
    sp_lo, sp_hi = ci(SP); se_lo, se_hi = ci(SE)
    return {'auroc': point['auroc'], 'auroc_ci_low': a_lo, 'auroc_ci_high': a_hi,
            'auprc': point['auprc'], 'auprc_ci_low': p_lo, 'auprc_ci_high': p_hi,
            'sens_at_spec90': point['sens_at_spec90'],
            'sens_ci_low': s_lo, 'sens_ci_high': s_hi,
            'threshold_spec90': thr90,
            'spec_at_sens80': point['spec_at_sens80'],
            'spec_at_sens80_ci_low': sp_lo, 'spec_at_sens80_ci_high': sp_hi,
            'realized_sens80': point['realized_sens80'],
            'realized_sens80_ci_low': se_lo, 'realized_sens80_ci_high': se_hi,
            'threshold_sens80': thr80}


# Paired bootstrap comparison

def paired_bootstrap_diff(y, p_prop, p_base, pats, thr_prop, thr_base,
                          thr80_prop, thr80_base,
                          n_bootstrap=10000, seed=20260526):
    """Return the difference (proposed − baseline), its 95% CI and a two-sided bootstrap p-value.

    Both models use the same resampled patients in each iteration.
    Each model uses its own validation threshold.
    """
    y = y.astype(int)
    uniq, pat2idx = _patient_index_map(pats)
    n_pats = len(uniq)

    d_auroc_pt = roc_auc_score(y, p_prop) - roc_auc_score(y, p_base)
    d_auprc_pt = average_precision_score(y, p_prop) - average_precision_score(y, p_base)
    d_sens_pt  = (sens_at_threshold(y, p_prop, thr_prop)
                  - sens_at_threshold(y, p_base, thr_base))
    d_spec80_pt = (spec_at_threshold(y, p_prop, thr80_prop)
                   - spec_at_threshold(y, p_base, thr80_base))

    rng = np.random.RandomState(seed)
    dA, dP, dS, dSP = [np.empty(n_bootstrap) for _ in range(4)]
    for b in range(n_bootstrap):
        samp = uniq[rng.randint(0, n_pats, size=n_pats)]
        idx = np.concatenate([pat2idx[pp] for pp in samp])
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            dA[b] = dP[b] = dS[b] = dSP[b] = np.nan
            continue
        dA[b] = roc_auc_score(yb, p_prop[idx]) - roc_auc_score(yb, p_base[idx])
        dP[b] = (average_precision_score(yb, p_prop[idx])
                 - average_precision_score(yb, p_base[idx]))
        dS[b] = (sens_at_threshold(yb, p_prop[idx], thr_prop)
                 - sens_at_threshold(yb, p_base[idx], thr_base))
        dSP[b] = (spec_at_threshold(yb, p_prop[idx], thr80_prop)
                  - spec_at_threshold(yb, p_base[idx], thr80_base))

    def summarize(arr, point):
        arr = arr[~np.isnan(arr)]
        lo, hi = np.percentile(arr, [2.5, 97.5])
        frac_pos = np.mean(arr > 0)
        p_val = 2 * min(frac_pos, 1 - frac_pos)
        p_val = min(max(p_val, 1.0 / (len(arr) + 1)), 1.0)  # lower bound 1/(B+1)
        return {'delta': float(point), 'ci_low': float(lo), 'ci_high': float(hi),
                'p_value': float(p_val), 'frac_proposed_higher': float(frac_pos)}

    return {'auroc': summarize(dA, d_auroc_pt),
            'auprc': summarize(dP, d_auprc_pt),
            'sens_at_spec90': summarize(dS, d_sens_pt),
            'spec_at_sens80': summarize(dSP, d_spec80_pt)}


# DeLong test

def _compute_midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def delong_test(y_true, p1, p2):
    """Return (auc1, auc2, z, p) of the paired DeLong test; patient clustering is not taken into account."""
    y_true = y_true.astype(int)
    pos = p1[y_true == 1], p2[y_true == 1]
    neg = p1[y_true == 0], p2[y_true == 0]
    m, n = len(pos[0]), len(neg[0])
    preds = [np.concatenate([pos[k], neg[k]]) for k in range(2)]

    aucs, V10, V01 = [], [], []
    for k in range(2):
        tx = _compute_midrank(preds[k][:m])
        ty = _compute_midrank(preds[k][m:])
        tz = _compute_midrank(preds[k])
        auc = (tz[:m].sum() / m - (m + 1) / 2.0) / n
        aucs.append(auc)
        V10.append((tz[:m] - tx) / n)
        V01.append(1.0 - (tz[m:] - ty) / m)
    V10 = np.array(V10); V01 = np.array(V01)

    S10 = np.cov(V10); S01 = np.cov(V01)
    S = S10 / m + S01 / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    if var <= 0:
        return float(aucs[0]), float(aucs[1]), 0.0, 1.0
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    p = 2 * (1 - norm.cdf(abs(z)))
    return float(aucs[0]), float(aucs[1]), float(z), float(p)


# Patient-clustered McNemar test

def clustered_mcnemar(y, pred_a, pred_b, pats):
    """McNemar test with a normal approximation on the per-patient mean of discordant predictions."""
    correct_a = (pred_a == y)
    correct_b = (pred_b == y)
    b_count = int(np.sum(correct_a & ~correct_b))
    c_count = int(np.sum(~correct_a & correct_b))

    diff = correct_a.astype(float) - correct_b.astype(float)
    uniq = np.unique(pats)
    per_pat = np.array([diff[pats == pp].mean() for pp in uniq])
    n = len(per_pat)
    mean_d = per_pat.mean()
    sd = per_pat.std(ddof=1)
    if sd == 0 or n < 2:
        p_value = 1.0
        z = 0.0
    else:
        se = sd / np.sqrt(n)
        z = mean_d / se
        p_value = 2 * (1 - norm.cdf(abs(z)))
    return {'mcnemar_b': b_count, 'mcnemar_c': c_count,
            'cluster_z': float(z), 'mcnemar_p_clustered': float(p_value)}


# Holm correction

def holm_correction(pvals):
    """Return Holm-adjusted p-values in the input order."""
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * pvals[i]
        running = max(running, val)
        adj[i] = min(running, 1.0)
    return adj


# Pair alignment

def align_pair(df_prop, df_base):
    """Join two prediction sets on patient-month and keep rows with the same label."""
    merged = df_prop.merge(df_base, on=['patientkey', 'time_step'],
                           suffixes=('_prop', '_base'))
    merged = merged[merged['y_true_prop'] == merged['y_true_base']]
    return merged.reset_index(drop=True)


# Main

def run_paired(prop_name, base_name, loaded, n_bootstrap, boot_seed):
    """Run all paired tests for one pair of models and return one output row."""
    pi, bi = loaded[prop_name], loaded[base_name]
    merged = align_pair(pi['test'], bi['test'])
    y  = merged['y_true_prop'].values.astype(int)
    pp = merged['y_prob_prop'].values.astype(float)
    pb = merged['y_prob_base'].values.astype(float)
    pats = merged['patientkey'].values

    pbd = paired_bootstrap_diff(y, pp, pb, pats, pi['thr90'], bi['thr90'],
                                pi['thr80'], bi['thr80'],
                                n_bootstrap=n_bootstrap, seed=boot_seed)
    _, _, dz, dp = delong_test(y, pp, pb)
    mc90 = clustered_mcnemar(y, (pp >= pi['thr90']).astype(int),
                             (pb >= bi['thr90']).astype(int), pats)
    mc80 = clustered_mcnemar(y, (pp >= pi['thr80']).astype(int),
                             (pb >= bi['thr80']).astype(int), pats)

    return {
        'proposed': prop_name, 'baseline': base_name,
        'n_rows': len(merged),
        'dAUROC': pbd['auroc']['delta'],
        'dAUROC_ci_low': pbd['auroc']['ci_low'],
        'dAUROC_ci_high': pbd['auroc']['ci_high'],
        'dAUROC_boot_p': pbd['auroc']['p_value'],
        'dAUPRC': pbd['auprc']['delta'],
        'dAUPRC_ci_low': pbd['auprc']['ci_low'],
        'dAUPRC_ci_high': pbd['auprc']['ci_high'],
        'dAUPRC_boot_p': pbd['auprc']['p_value'],
        'dSens90': pbd['sens_at_spec90']['delta'],
        'dSens90_ci_low': pbd['sens_at_spec90']['ci_low'],
        'dSens90_ci_high': pbd['sens_at_spec90']['ci_high'],
        'dSens90_boot_p': pbd['sens_at_spec90']['p_value'],
        'dSpec80': pbd['spec_at_sens80']['delta'],
        'dSpec80_ci_low': pbd['spec_at_sens80']['ci_low'],
        'dSpec80_ci_high': pbd['spec_at_sens80']['ci_high'],
        'dSpec80_boot_p': pbd['spec_at_sens80']['p_value'],
        'delong_z': dz, 'delong_p': dp,
        'mcnemar_b_spec90': mc90['mcnemar_b'],
        'mcnemar_c_spec90': mc90['mcnemar_c'],
        'mcnemar_p_spec90_clustered': mc90['mcnemar_p_clustered'],
        'mcnemar_b_sens80': mc80['mcnemar_b'],
        'mcnemar_c_sens80': mc80['mcnemar_c'],
        'mcnemar_p_sens80_clustered': mc80['mcnemar_p_clustered'],
    }


def main():
    # Paths and settings
    SEQ_DIR     = 'outputs_final/seq_gru/predictions'
    SEQ_LLR_DIR = 'outputs_final/seq_llr_gru/predictions'
    TREES_DIR   = 'outputs_final/trees/predictions'
    OUTPUT_DIR  = 'outputs_final/paper_stats'
    HIDDEN_SIZE = 64
    N_BOOTSTRAP = 10000
    BOOT_SEED   = 20260526

    h = HIDDEN_SIZE
    dirs = {'seq': SEQ_DIR, 'seq_llr': SEQ_LLR_DIR, 'trees': TREES_DIR}

    # Family A: Late-Gated against the other models
    PROPOSED_MAIN = ('Late-Gated', f'Late-Gated_h{h}', 'seq')
    BASELINES_MAIN = [
        ('Concat-seq',         f'Concat-seq_h{h}',                'seq'),
        ('D-seq',              f'D-seq_h{h}',                     'seq'),
        ('Late-Linear',        f'Late-Linear_h{h}',               'seq'),
        ('XGBoost',            'XGBoost',                          'trees'),
        ('LightGBM',           'LightGBM',                         'trees'),
        ('RandomForest',       'RandomForest',                     'trees'),
    ]
    PRIMARY_BASELINE = 'Concat-seq'

    # Family B: each model with and without the log error-ratio
    LLR_PAIRS = [
        ('Late-Gated',  ('Late-Gated+LLR',  f'Late-Gated_h{h}',  'seq_llr'),
                        ('Late-Gated',      f'Late-Gated_h{h}',  'seq')),
        ('D-seq',       ('D-seq+LLR',       f'D-seq_h{h}',       'seq_llr'),
                        ('D-seq',           f'D-seq_h{h}',       'seq')),
        ('Late-Linear', ('Late-Linear+LLR', f'Late-Linear_h{h}', 'seq_llr'),
                        ('Late-Linear',     f'Late-Linear_h{h}', 'seq')),
        ('Concat-seq',  ('Concat-seq+LLR',  f'Concat-seq_h{h}',  'seq_llr'),
                        ('Concat-seq',      f'Concat-seq_h{h}',  'seq')),
    ]

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"\n{'='*78}")
    print(f"  Paper statistics v3 — Late-Gated fusion, h = {HIDDEN_SIZE}")
    print(f"  Family A (main):  Late-Gated vs 6 baselines")
    print(f"                    PRIMARY = Late-Gated vs {PRIMARY_BASELINE}  (alpha={ALPHA}, no correction)")
    print(f"                    5 exploratory tests, Holm-corrected on ΔAUROC")
    print(f"  Family B (LLR):   4 paired +LLR vs base ablation tests")
    print(f"                    raw bootstrap p, planned ablation, NO Holm")
    print(f"  Bootstrap:        {N_BOOTSTRAP} resamples, patient-clustered")
    print(f"{'='*78}\n")

    # Models to load: (display name, file prefix, folder, role)
    specs = []
    specs.append((PROPOSED_MAIN[0], PROPOSED_MAIN[1], PROPOSED_MAIN[2], 'proposed'))
    for nm, pre, fol in BASELINES_MAIN:
        specs.append((nm, pre, fol, 'baseline'))
    for _, (plus_nm, plus_pre, plus_fol), _ in LLR_PAIRS:
        specs.append((plus_nm, plus_pre, plus_fol, 'llr_variant'))

    seen = set()
    specs_unique = []
    for s in specs:
        if s[0] in seen:
            continue
        seen.add(s[0])
        specs_unique.append(s)

    # Thresholds are selected on the validation set.
    print("── Loading models, computing Spec@90 and Sens@80 thresholds (on validation) ──\n")
    loaded = {}
    for name, prefix, folder, role in specs_unique:
        df_test, n_seeds = load_and_average(dirs[folder], prefix, 'test')
        df_val,  _       = load_and_average(dirs[folder], prefix, 'val')
        thr90 = find_threshold_spec90(df_val['y_true'].values, df_val['y_prob'].values)
        thr80 = find_threshold_sens80(df_val['y_true'].values, df_val['y_prob'].values)
        loaded[name] = {'test': df_test, 'val': df_val,
                        'thr90': thr90, 'thr80': thr80,
                        'n_seeds': n_seeds, 'role': role,
                        'prefix': prefix, 'folder': folder}
        print(f"  {name:<22} {n_seeds} seeds, "
              f"{df_test['patientkey'].nunique():>4} patients, "
              f"{int(df_test['y_true'].sum()):>4} pos rows, "
              f"thr90={thr90:.4f}, thr80={thr80:.4f}")

    print(f"\n── Per-model 95% bootstrap CIs ──\n")
    main_rows = []
    for name, prefix, folder, role in specs_unique:
        info = loaded[name]
        boot = bootstrap_ci_single_model(info['test'], info['thr90'], info['thr80'],
                                         n_bootstrap=N_BOOTSTRAP, seed=BOOT_SEED)
        main_rows.append({'model': name, 'role': role,
                          'n_seeds': info['n_seeds'],
                          'file_prefix': prefix, 'folder': folder,
                          **boot})
        print(f"  {name:<22} "
              f"AUROC={boot['auroc']:.4f} [{boot['auroc_ci_low']:.4f},{boot['auroc_ci_high']:.4f}]   "
              f"AUPRC={boot['auprc']:.4f} [{boot['auprc_ci_low']:.4f},{boot['auprc_ci_high']:.4f}]   "
              f"Sens@90={boot['sens_at_spec90']:.4f} [{boot['sens_ci_low']:.4f},{boot['sens_ci_high']:.4f}]   "
              f"Spec@80={boot['spec_at_sens80']:.4f} [{boot['spec_at_sens80_ci_low']:.4f},{boot['spec_at_sens80_ci_high']:.4f}] "
              f"(realized sens={boot['realized_sens80']:.4f})")
    pd.DataFrame(main_rows).to_csv(
        os.path.join(OUTPUT_DIR, 'all_models_descriptive.csv'), index=False)

    # Family A
    print(f"\n── Family A: main paired tests vs Late-Gated ──\n")
    main_a = []
    for base_name, _, _ in BASELINES_MAIN:
        row = run_paired(PROPOSED_MAIN[0], base_name, loaded,
                         N_BOOTSTRAP, BOOT_SEED)
        row['tier'] = ('PRIMARY' if base_name == PRIMARY_BASELINE
                       else 'exploratory')
        main_a.append(row)
        star = ' [PRIMARY]' if row['tier'] == 'PRIMARY' else ''
        print(f"  Late-Gated vs {base_name:<22} "
              f"ΔAUROC={row['dAUROC']:+.4f} "
              f"[{row['dAUROC_ci_low']:+.4f},{row['dAUROC_ci_high']:+.4f}] "
              f"boot_p={row['dAUROC_boot_p']:.4f}  DeLong_p={row['delong_p']:.4f}{star}")
        print(f"  {'':<13}{'':<22} "
              f"ΔSpec80={row['dSpec80']:+.4f} "
              f"[{row['dSpec80_ci_low']:+.4f},{row['dSpec80_ci_high']:+.4f}] "
              f"boot_p={row['dSpec80_boot_p']:.4f}")
    df_a = pd.DataFrame(main_a)

    # Holm correction within the five non-primary comparisons
    expl_mask = df_a['tier'] == 'exploratory'
    expl = df_a[expl_mask].copy()
    if len(expl):
        expl['dAUROC_boot_p_holm'] = holm_correction(expl['dAUROC_boot_p'].values)
        expl['dSpec80_boot_p_holm'] = holm_correction(expl['dSpec80_boot_p'].values)
        df_a = df_a.merge(
            expl[['proposed', 'baseline',
                  'dAUROC_boot_p_holm', 'dSpec80_boot_p_holm']],
            on=['proposed', 'baseline'], how='left')
    df_a.to_csv(os.path.join(OUTPUT_DIR, 'paired_tests_main.csv'), index=False)

    print(f"\n  Holm correction applied within 5 exploratory ΔAUROC p-values:")
    for _, r in df_a.iterrows():
        if r['tier'] == 'exploratory':
            print(f"    Late-Gated vs {r['baseline']:<22} "
                  f"raw p={r['dAUROC_boot_p']:.4f}  → Holm p={r['dAUROC_boot_p_holm']:.4f}")

    print(f"\n  Holm correction applied within 5 exploratory ΔSpec@Sens80 p-values:")
    for _, r in df_a.iterrows():
        if r['tier'] == 'exploratory':
            print(f"    Late-Gated vs {r['baseline']:<22} "
                  f"raw p={r['dSpec80_boot_p']:.4f}  → Holm p={r['dSpec80_boot_p_holm']:.4f}")

    # Family B
    print(f"\n── Family B: LLR ablation paired tests (+LLR vs base) ──\n")
    llr_rows = []
    for arch, (plus_nm, _, _), (base_nm, _, _) in LLR_PAIRS:
        row = run_paired(plus_nm, base_nm, loaded, N_BOOTSTRAP, BOOT_SEED)
        row['architecture'] = arch
        row['tier'] = 'planned_ablation'
        llr_rows.append(row)
        print(f"  {plus_nm:<20} vs {base_nm:<14} "
              f"ΔAUROC={row['dAUROC']:+.4f} "
              f"[{row['dAUROC_ci_low']:+.4f},{row['dAUROC_ci_high']:+.4f}] "
              f"boot_p={row['dAUROC_boot_p']:.4f}  DeLong_p={row['delong_p']:.4f}")
        print(f"  {'':<20}    {'':<14} "
              f"ΔSpec80={row['dSpec80']:+.4f} "
              f"[{row['dSpec80_ci_low']:+.4f},{row['dSpec80_ci_high']:+.4f}] "
              f"boot_p={row['dSpec80_boot_p']:.4f}")
    df_b = pd.DataFrame(llr_rows)
    df_b.to_csv(os.path.join(OUTPUT_DIR, 'paired_tests_llr_ablation.csv'), index=False)

    print(f"\n{'='*78}\n  FINAL SUMMARY\n{'='*78}")
    pr = df_a[df_a['tier'] == 'PRIMARY'].iloc[0]
    sig_primary = pr['dAUROC_ci_low'] > 0 or pr['dAUROC_ci_high'] < 0
    print(f"\n  PRIMARY (pre-registered): Late-Gated vs {PRIMARY_BASELINE}")
    print(f"    ΔAUROC = {pr['dAUROC']:+.4f} "
          f"[{pr['dAUROC_ci_low']:+.4f}, {pr['dAUROC_ci_high']:+.4f}]   "
          f"boot_p = {pr['dAUROC_boot_p']:.4f}   DeLong_p = {pr['delong_p']:.4f}")
    print(f"    {'SIGNIFICANT (CI excludes 0)' if sig_primary else 'NOT significant (CI includes 0)'}")
    print(f"\n  EXPLORATORY (Holm-corrected, family of 5):")
    for _, r in df_a[df_a['tier'] == 'exploratory'].iterrows():
        sig = r['dAUROC_boot_p_holm'] < ALPHA
        flag = '*' if sig else ' '
        print(f"    [{flag}] vs {r['baseline']:<22} "
              f"ΔAUROC={r['dAUROC']:+.4f}  Holm_p={r['dAUROC_boot_p_holm']:.4f}")
    print(f"\n  LLR ABLATION (planned, raw bootstrap p, no correction):")
    for _, r in df_b.iterrows():
        sig = r['dAUROC_boot_p'] < ALPHA
        flag = '*' if sig else ' '
        print(f"    [{flag}] {r['proposed']:<20} vs {r['baseline']:<14} "
              f"ΔAUROC={r['dAUROC']:+.4f}  raw_p={r['dAUROC_boot_p']:.4f}")

    print(f"\n  Files in {OUTPUT_DIR}/:")
    print(f"    - all_models_descriptive.csv     (per-model AUROC/AUPRC/Sens + 95% CIs)")
    print(f"    - paired_tests_main.csv          (Family A: 1 primary + 5 exploratory + Holm)")
    print(f"    - paired_tests_llr_ablation.csv  (Family B: 4 +LLR vs base, raw p)\n")


if __name__ == '__main__':
    main()