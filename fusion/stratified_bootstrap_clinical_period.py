"""Model comparison within five periods after transplantation.

Periods are defined by the days in which the predicted infection would occur:
  first month (0-30 d), months 2-6 (31-180 d), months 7-12 (181-360 d),
  year 2 (361-720 d) and years 3-10 (721-3600 d).
The label at time step t covers days (30t, 30t + 30].

Predictions are averaged across seeds before analysis.
Thresholds are selected on the validation set within each period.
Calibration uses one Platt calibrator fitted on the whole validation set.
Confidence intervals use a patient-clustered bootstrap that shares resamples across models.
Late-Gated is compared with GRU-Dyn, XGBoost and GRU-Naïve with a paired bootstrap.

Outputs: clinical_period_results.csv and clinical_period_paired.csv in OUTPUT_DIR,
and fig_clinical_period_bars in OUTPUT_DIR_FIG.
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.metrics import roc_curve
import warnings
warnings.filterwarnings('ignore')

from calibration import fit_calibrator
from calibration_statistical_test import (calibration_slope,
                                          expected_calibration_error)


# Paths and settings
SEQ_DIR     = 'outputs_final/seq_gru/predictions'
SEQ_LLR_DIR = 'outputs_final/seq_llr_gru/predictions'
TREES_DIR   = 'outputs_final/trees/predictions'
OUTPUT_DIR  = 'outputs_final/paper_stats/clinical_periods'
OUTPUT_DIR_FIG  = 'outputs_final/paper_explorations/figures'

HIDDEN_SIZE = 64
PRIMARY_MODEL = 'Late-Gated'
N_BOOTSTRAP = 10000
BOOT_SEED   = 20260526

# Minimum number of positive patient-months in a reported period
MIN_PERIOD_POS = 10

# Minimum fraction of valid bootstrap replicates for a reported CI
MIN_BOOT_VALID_FRAC = 0.90

# Operating point
MIN_SENS = 0.80

# Threshold fitted on validation, per period ('period') or on the whole set ('global')
THRESHOLD_SCOPE = 'period'

# Calibration
N_BINS = 10
CAL_METHOD = 'platt'

# Platt calibrator fitted on the whole validation set ('global') or per period ('period')
CALIBRATION_SCOPE = 'global'

# (display name, file prefix, predictions folder)
MODEL_REGISTRY = [
    ('Random forest', 'RandomForest', TREES_DIR),
    ('LightGBM',      'LightGBM', TREES_DIR),
    ('XGBoost',       'XGBoost', TREES_DIR),
    ('GRU-Naïve',     f'Concat-seq_h{HIDDEN_SIZE}', SEQ_DIR),
    ('GRU-Dyn',         f'D-seq_h{HIDDEN_SIZE}', SEQ_DIR),
    ('Late-Linear',   f'Late-Linear_h{HIDDEN_SIZE}', SEQ_DIR),
    ('Late-Gated',    f'Late-Gated_h{HIDDEN_SIZE}', SEQ_DIR),
]

# Periods as (label, first day excluded, last day included)
CLINICAL_PERIODS = [
    ('First month\n0-30 d',      0,    30),
    ('Months 2-6\n31-180 d',     30,   180),
    ('Months 7-12\n181-360 d',   180,  360),
    ('Year 2\n361-720 d',        360,  720),
    ('Years 3-10\n721-3600 d',   720,  3600),
]

# Okabe-Ito colour-blind safe palette, in registry order
PALETTE = ['#56B4E9',
           '#004C6D',
           '#0072B2',
           '#009E73',
           '#9A9A9A',
           '#E69F00',
           '#D55E00']

METRICS = ['AUROC', 'AUPRC', 'SPEC_AT_SENS80', 'ECE', 'SLOPE']
PLOT_METRICS = ['AUROC', 'SPEC_AT_SENS80']

PANEL_TEXT = {
    'AUROC': 'Discrimination by clinical period',
    'AUPRC': 'Precision-recall by clinical period',
    'SPEC_AT_SENS80': f'Specificity at {MIN_SENS:.0%} sensitivity',
    'ECE': f'Calibration error ({N_BINS}-bin ECE, calibrated)',
    'SLOPE': 'Calibration slope (calibrated)',
}

PAIRED_CONTRASTS = [('Late-Gated', 'GRU-Dyn'),
                    ('Late-Gated', 'XGBoost'),
                    ('Late-Gated', 'GRU-Naïve')]
PAIRED_METRICS = ['AUROC', 'SPEC_AT_SENS80']


# Metrics

def fast_auc(y, p):
    """Return the AUROC from average ranks; equal to sklearn.roc_auc_score."""
    n = y.shape[0]
    n_pos = int(y.sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    order = np.argsort(p)
    p_s, y_s = p[order], y[order]
    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = p_s[1:] != p_s[:-1]
    starts = np.flatnonzero(change)
    counts = np.diff(np.append(starts, n))
    gid = np.cumsum(change) - 1
    avg_rank = (starts + (counts - 1) / 2.0)[gid] + 1.0
    return (avg_rank[y_s == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def fast_ap(y, p):
    """Return the average precision; equal to sklearn.metrics.average_precision_score."""
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == len(y):
        return np.nan
    order = np.argsort(-p)
    y_s, p_s = y[order], p[order]
    tp = np.cumsum(y_s)
    k = np.arange(1, len(y_s) + 1)
    last = np.empty(len(p_s), dtype=bool)
    last[:-1] = p_s[:-1] != p_s[1:]
    last[-1] = True
    prec = tp[last] / k[last]
    rec = tp[last] / n_pos
    d_rec = np.diff(np.concatenate([[0.0], rec]))
    return float(np.sum(prec * d_rec))


def _slope_or_nan(y, p):
    """Return the calibration slope, or NaN if the fit fails."""
    try:
        return calibration_slope(y, p)
    except Exception:
        return np.nan


def threshold_at_sensitivity(y, p, min_sens=MIN_SENS):
    """Return the threshold with the highest specificity at sensitivity >= min_sens."""
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan
    fpr, tpr, thr = roc_curve(y, p)
    mask = tpr >= min_sens
    if not mask.any():
        return float(thr[np.argmin(np.abs(tpr - min_sens))])
    spec = 1.0 - fpr
    return float(thr[mask][np.argmax(spec[mask])])


def spec_sens_at_threshold(y, p, thr):
    """Return (specificity, sensitivity) at a fixed threshold."""
    if not np.isfinite(thr):
        return np.nan, np.nan
    pred = p >= thr
    pos = y == 1
    neg = ~pos
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    spec = np.count_nonzero(~pred & neg) / n_neg if n_neg else np.nan
    sens = np.count_nonzero(pred & pos) / n_pos if n_pos else np.nan
    return spec, sens


def load_and_average(predictions_dir, prefix, split='test'):
    """Return the mean predicted probability across seeds per patient-month, as in statistical_test.py."""
    if split == 'test':
        pattern = os.path.join(predictions_dir, f'{prefix}_seed*.csv')
        files = [f for f in glob.glob(pattern) if not f.endswith('_val.csv')]
    else:
        files = glob.glob(os.path.join(predictions_dir, f'{prefix}_seed*_val.csv'))
    files = sorted(files)
    if not files:
        raise FileNotFoundError(f"No {split} files for '{prefix}' in {predictions_dir}")

    dfs = [pd.read_csv(f)[['patientkey', 'time_step', 'y_true', 'y_prob']]
           for f in files]
    avg = (pd.concat(dfs, ignore_index=True)
             .groupby(['patientkey', 'time_step'], sort=False)
             .agg(y_true=('y_true', 'first'), y_prob=('y_prob', 'mean'))
             .reset_index())
    avg = avg[avg['y_true'].isin([0, 1])].dropna(subset=['y_prob'])
    return avg.reset_index(drop=True), len(files)


def period_to_timesteps(start_day, end_day):
    """Return the first and last time step of the period (start_day, end_day] in days."""
    if start_day % 30 or end_day % 30:
        raise ValueError(f"Period bounds must be multiples of 30 "
                         f"(got {start_day}, {end_day}).")
    return start_day // 30, end_day // 30 - 1


# Bootstrap

def build_patient_index(pats):
    """Return the patients and the row positions of each patient."""
    uniq = np.unique(pats)
    return uniq, [np.flatnonzero(pats == pp) for pp in uniq]


def bootstrap_period(model_arrays, thresholds, pats, n_bootstrap, seed):
    """Return point estimates, CIs and paired differences for all models in one period.

    model_arrays maps a model to (y, raw probabilities, calibrated probabilities), in the same row order.
    The same resampled patients are used for all models.
    Discrimination uses raw probabilities; ECE and calibration slope use calibrated probabilities.
    Thresholds are fixed across replicates.
    """
    uniq, pat2idx = build_patient_index(pats)
    n_pats = len(uniq)
    names = list(model_arrays)

    point = {}
    for nm in names:
        y, p, pc = model_arrays[nm]
        spec, sens = spec_sens_at_threshold(y, p, thresholds[nm])
        point[nm] = {'AUROC': fast_auc(y, p), 'AUPRC': fast_ap(y, p),
                     'SPEC_AT_SENS80': spec, 'realized_sens': sens,
                     'ECE': expected_calibration_error(y, pc, N_BINS),
                     'SLOPE': _slope_or_nan(y, pc)}

    draws = {nm: {m: np.full(n_bootstrap, np.nan) for m in METRICS}
             for nm in names}

    rng = np.random.RandomState(seed)
    for b in range(n_bootstrap):
        pick = rng.randint(0, n_pats, size=n_pats)
        idx = np.concatenate([pat2idx[i] for i in pick])
        for nm in names:
            y, p, pc = model_arrays[nm]
            yb, pb, pcb = y[idx], p[idx], pc[idx]
            if 0 < yb.sum() < len(yb):
                draws[nm]['AUROC'][b] = fast_auc(yb, pb)
                draws[nm]['AUPRC'][b] = fast_ap(yb, pb)
                draws[nm]['SPEC_AT_SENS80'][b] = \
                    spec_sens_at_threshold(yb, pb, thresholds[nm])[0]
                draws[nm]['ECE'][b] = expected_calibration_error(yb, pcb, N_BINS)
                draws[nm]['SLOPE'][b] = _slope_or_nan(yb, pcb)

    out = {}
    for nm in names:
        out[nm] = {'realized_sens': point[nm]['realized_sens'],
                   'threshold': thresholds[nm]}
        for metric in METRICS:
            arr = draws[nm][metric]
            n_ok = int(np.isfinite(arr).sum())
            if n_ok >= MIN_BOOT_VALID_FRAC * n_bootstrap:
                lo = float(np.nanpercentile(arr, 2.5))
                hi = float(np.nanpercentile(arr, 97.5))
            else:
                lo = hi = np.nan
            out[nm][metric] = {
                'point': point[nm][metric],
                'ci_lo': lo, 'ci_hi': hi,
                'n_failed': n_bootstrap - n_ok,
            }

    paired = []
    for a, b_ in PAIRED_CONTRASTS:
        if a not in draws or b_ not in draws:
            continue
        for metric in PAIRED_METRICS:
            d = draws[a][metric] - draws[b_][metric]
            d = d[np.isfinite(d)]
            if len(d) < MIN_BOOT_VALID_FRAC * n_bootstrap:
                continue
            p_two = 2 * min((d <= 0).mean(), (d >= 0).mean())
            p_two = max(min(p_two, 1.0), 1.0 / (len(d) + 1))
            paired.append({
                'model_a': a, 'model_b': b_, 'metric': metric,
                'diff': point[a][metric] - point[b_][metric],
                'ci_lo': float(np.percentile(d, 2.5)),
                'ci_hi': float(np.percentile(d, 97.5)),
                'boot_p': float(p_two), 'n_boot_valid': int(len(d)),
            })
    out['_paired'] = paired

    return out


# Computation

def compute_all():
    """Compute metrics for every period and model and save the paired comparisons."""
    print(f"\n  Loading {len(MODEL_REGISTRY)} models "
          f"(threshold scope: {THRESHOLD_SCOPE}) ...")
    preds, preds_val = {}, {}
    for name, prefix, pdir in MODEL_REGISTRY:
        df, n_seeds = load_and_average(pdir, prefix, 'test')
        dv, _ = load_and_average(pdir, prefix, 'val')
        preds[name] = df
        preds_val[name] = dv
        print(f"    {name:<20} {len(df):>6} test / {len(dv):>6} val windows, "
              f"{n_seeds} seeds, pooled AUROC="
              f"{fast_auc(df['y_true'].values.astype(int), df['y_prob'].values):.4f}")

    ref_key = set(map(tuple,
                      preds[PRIMARY_MODEL][['patientkey', 'time_step']].values))
    for name, df in preds.items():
        if set(map(tuple, df[['patientkey', 'time_step']].values)) != ref_key:
            raise ValueError(f"{name} covers a different window set than "
                             f"{PRIMARY_MODEL} — cannot compare paired.")

    global_thr = {nm: threshold_at_sensitivity(
                        dv['y_true'].values.astype(int),
                        dv['y_prob'].values.astype(np.float64))
                  for nm, dv in preds_val.items()}

    global_cal = {nm: fit_calibrator(dv['y_prob'].values,
                                     dv['y_true'].values.astype(int),
                                     method=CAL_METHOD)
                  for nm, dv in preds_val.items()}

    rows = []
    paired_rows = []
    for label, d_lo, d_hi in CLINICAL_PERIODS:
        t_lo, t_hi = period_to_timesteps(d_lo, d_hi)
        flat_label = label.replace('\n', ' ')

        base = preds[PRIMARY_MODEL]
        sub = base[(base['time_step'] >= t_lo) & (base['time_step'] <= t_hi)]
        n_obs = len(sub)
        n_pos = int(sub['y_true'].sum())
        n_pat = sub['patientkey'].nunique()
        prevalence = n_pos / n_obs if n_obs else np.nan

        print(f"\n  {flat_label}  (time_step {t_lo}-{t_hi})  "
              f"n={n_obs}  pos={n_pos}  prev={100*prevalence:.2f}%  patients={n_pat}")

        if n_pos < MIN_PERIOD_POS:
            print(f"    [skip] fewer than {MIN_PERIOD_POS} positives")
            continue

        model_arrays, thresholds = {}, {}
        for name, df in preds.items():
            s = (df[(df['time_step'] >= t_lo) & (df['time_step'] <= t_hi)]
                 .sort_values(['patientkey', 'time_step']))
            y_s = s['y_true'].values.astype(int)
            p_s = s['y_prob'].values.astype(np.float64)

            dv = preds_val[name]
            v = dv[(dv['time_step'] >= t_lo) & (dv['time_step'] <= t_hi)]

            if CALIBRATION_SCOPE == 'global':
                cal = global_cal[name]
            else:
                cal = fit_calibrator(v['y_prob'].values,
                                     v['y_true'].values.astype(int),
                                     method=CAL_METHOD)
            model_arrays[name] = (y_s, p_s, cal(p_s))

            if THRESHOLD_SCOPE == 'global':
                thresholds[name] = global_thr[name]
            else:
                thresholds[name] = threshold_at_sensitivity(
                    v['y_true'].values.astype(int),
                    v['y_prob'].values.astype(np.float64))

        pats = sub.sort_values(['patientkey', 'time_step'])['patientkey'].values
        res = bootstrap_period(model_arrays, thresholds, pats,
                               N_BOOTSTRAP, BOOT_SEED)
        for pr in res['_paired']:
            paired_rows.append({'period': flat_label, 'day_from': d_lo, 'day_to': d_hi,
                                'n_obs': n_obs, 'n_pos': n_pos, **pr})

        for name, _, _ in MODEL_REGISTRY:
            for metric in METRICS:
                r = res[name][metric]
                rows.append({
                    'period': flat_label, 'period_label': label,
                    'day_from': d_lo, 'day_to': d_hi,
                    'time_step_lo': t_lo, 'time_step_hi': t_hi,
                    'model': name, 'metric': metric,
                    'value': r['point'], 'ci_lo': r['ci_lo'], 'ci_hi': r['ci_hi'],
                    'n_obs': n_obs, 'n_pos': n_pos, 'n_patients': n_pat,
                    'prevalence': prevalence,
                    'threshold': res[name]['threshold'],
                    'threshold_scope': THRESHOLD_SCOPE,
                    'cal_method': CAL_METHOD,
                    'calibration_scope': CALIBRATION_SCOPE,
                    'realized_sens': res[name]['realized_sens'],
                    'n_boot_failed': r['n_failed'],
                })
            a, p, s = (res[name]['AUROC'], res[name]['AUPRC'],
                       res[name]['SPEC_AT_SENS80'])
            e, sl = res[name]['ECE'], res[name]['SLOPE']
            fail = f" [{sl['n_failed']} slope fits failed]" if sl['n_failed'] else ""
            print(f"    {name:<20} AUROC {a['point']:.3f} "
                  f"[{a['ci_lo']:.3f},{a['ci_hi']:.3f}]   "
                  f"AUPRC {p['point']:.3f} [{p['ci_lo']:.3f},{p['ci_hi']:.3f}]   "
                  f"Spec@Sens80 {s['point']:.3f} "
                  f"[{s['ci_lo']:.3f},{s['ci_hi']:.3f}]   "
                  f"ECE {e['point']:.4f} [{e['ci_lo']:.4f},{e['ci_hi']:.4f}]   "
                  f"slope {sl['point']:.3f} "
                  f"[{sl['ci_lo']:.3f},{sl['ci_hi']:.3f}]{fail}  "
                  f"(realized sens {res[name]['realized_sens']:.3f}, "
                  f"no-skill AUPRC {prevalence:.3f})")

    pd.DataFrame(paired_rows).to_csv(
        os.path.join(OUTPUT_DIR, 'clinical_period_paired.csv'), index=False)
    return pd.DataFrame(rows)


# Figure

def _model_colours():
    """Return the colour of each model."""
    names = [m[0] for m in MODEL_REGISTRY]
    return {nm: PALETTE[i % len(PALETTE)] for i, nm in enumerate(names)}


def fig_bars(df, path):
    """Plot grouped bars by period, with one panel per metric in PLOT_METRICS."""
    colours = _model_colours()
    models = [m[0] for m in MODEL_REGISTRY if m[0] in set(df['model'])]
    periods = [p[0] for p in CLINICAL_PERIODS if p[0] in set(df['period_label'])]
    metrics = [m for m in PLOT_METRICS if m in set(df['metric'])]

    fig, axes = plt.subplots(len(metrics), 1,
                             figsize=(max(8.0, 2.1 * len(periods)),
                                      4.3 * len(metrics)),
                             sharex=True, squeeze=False)
    axes = axes[:, 0]
    width = 0.9 / max(len(models), 1)
    x = np.arange(len(periods))

    for ax, metric in zip(axes, metrics):
        sub = df[df['metric'] == metric]
        for mi, nm in enumerate(models):
            vals, los, his = [], [], []
            for per in periods:
                r = sub[(sub['model'] == nm) & (sub['period_label'] == per)]
                if r.empty:
                    vals.append(np.nan); los.append(0); his.append(0)
                else:
                    r = r.iloc[0]
                    vals.append(r['value'])
                    los.append(max(r['value'] - r['ci_lo'], 0))
                    his.append(max(r['ci_hi'] - r['value'], 0))
            pos = x - 0.45 + width * (mi + 0.5)
            is_primary = (nm == PRIMARY_MODEL)
            ax.bar(pos, vals, width * 0.88, color=colours[nm],
                   edgecolor='black' if is_primary else 'white',
                   linewidth=1.6 if is_primary else 0.6,
                   zorder=3 if is_primary else 2)
            ax.errorbar(pos, vals, yerr=[los, his], fmt='none',
                        ecolor='#333', elinewidth=0.8, capsize=1.8, zorder=4)

        if metric == 'AUROC':
            lo = min(0.48, float(sub['ci_lo'].min()) - 0.03)
            hi = max(0.62, float(sub['ci_hi'].max()) + 0.03)
            ax.set_ylim(max(0.0, lo), min(1.0, hi))
            ax.set_ylabel('AUROC (95% CI)', fontsize=11)

        elif metric == 'AUPRC':
            for pi, per in enumerate(periods):
                prev = sub[sub['period_label'] == per]['prevalence'].iloc[0]
                ax.plot([pi - 0.46, pi + 0.46], [prev, prev],
                        color='#c62828', ls='--', lw=1.4, zorder=5)
                ax.text(pi + 0.46, prev, f'{prev:.2f}', fontsize=9,
                        color='#c62828', va='center', ha='left', zorder=6)
            ns_handle = Line2D([], [], color='#c62828', ls='--', lw=1.4,
                               label='no-skill (prevalence)')
            ax.legend(handles=[ns_handle], fontsize=8.5, frameon=False,
                      loc='upper right')
            ax.set_ylabel('AUPRC (95% CI)', fontsize=11)

        elif metric == 'ECE':
            ax.set_ylim(0, max(0.01, float(sub['ci_hi'].max()) * 1.12))
            ax.set_ylabel(f'ECE ({N_BINS} bins)\n(95% CI)', fontsize=11)

        elif metric == 'SLOPE':
            ax.axhline(1.0, color='#999', ls='--', lw=1.3, zorder=6)
            ax.text(len(periods) - 0.25, 1.01, 'ideal', fontsize=9.5,
                    color='#999', ha='right', va='bottom')
            lo = min(0.8, float(sub['ci_lo'].min()) - 0.05)
            hi = max(1.2, float(sub['ci_hi'].max()) + 0.05)
            ax.set_ylim(lo, hi)
            ax.set_ylabel('Calibration slope\n(95% CI)', fontsize=11)

        else:
            top = min(1.0, max(0.35, float(sub['ci_hi'].max()) * 1.10))
            ax.set_ylim(0, top)
            ax.set_ylabel(f'Specificity at sensitivity'f'\u2265 {MIN_SENS:.0%}\n(95% CI)', fontsize=11)

        ax.set_xticks(x)
        ax.set_xticklabels(periods, fontsize=11)
        ax.grid(axis='y', alpha=0.25, lw=0.6)
        ax.tick_params(axis='both', labelsize=10)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)

    for i, (ax, metric) in enumerate(zip(axes, metrics)):
        ax.text(-0.10, 1.02, chr(ord('A') + i), transform=ax.transAxes,
                fontsize=16, fontweight='bold', va='bottom', ha='left')
        ax.text(-0.045, 1.025, PANEL_TEXT.get(metric, ''), transform=ax.transAxes,
                fontsize=13, fontweight='medium', va='bottom', ha='left')

    ns = (df[df['metric'] == 'AUROC']
          .drop_duplicates('period_label').set_index('period_label'))
    axes[-1].set_xticklabels(
        [f"{p}\n(n={ns.loc[p, 'n_obs']:,}, {ns.loc[p, 'n_pos']} events)"
         for p in periods], fontsize=10)

    handles = [Patch(facecolor=colours[nm],
                     edgecolor='black' if nm == PRIMARY_MODEL else 'white',
                     linewidth=1.6 if nm == PRIMARY_MODEL else 0.6,
                     label=nm)
               for nm in models]
    fig.legend(handles=handles, ncol=len(models), loc='upper center',
               bbox_to_anchor=(0.5, 1.02), frameon=False, fontsize=10,
               columnspacing=1.2, handletextpad=0.6, handlelength=1.8,
               handleheight=1.25)

    fig.tight_layout(rect=[0, 0, 1, 0.95])

    base, _ = os.path.splitext(path)
    for ext in ('.png', '.svg'):
        out = base + ext
        fig.savefig(out, dpi=300, bbox_inches='tight')
        print(f"  saved {out}")

    plt.close(fig)


# Main

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR_FIG, exist_ok=True)
    print(f"\n{'=' * 70}")
    print(f"  CLINICAL PERIOD COMPARISON — {N_BOOTSTRAP:,} patient-clustered resamples")
    print(f"{'=' * 70}")

    csv_path = os.path.join(OUTPUT_DIR, 'clinical_period_results.csv')

    if os.path.isfile(csv_path):
        df = pd.read_csv(csv_path)
        print(f"\n  load {csv_path}")
    else:
        df = compute_all()
        df.drop(columns=['period_label']).to_csv(csv_path, index=False)
        print(f"\n  saved {csv_path}")

    if df.empty:
        print("\n  No reportable periods. Check paths and MIN_PERIOD_POS.")
        return

    label_by_flat = {lbl.replace('\n', ' '): lbl for lbl, _, _ in CLINICAL_PERIODS}
    df['period_label'] = df['period'].map(label_by_flat)

    missing_m = [m[0] for m in MODEL_REGISTRY if m[0] not in set(df['model'])]
    missing_k = [k for k in METRICS if k not in set(df['metric'])]
    if missing_m or missing_k:
        raise ValueError(f"{csv_path} is stale (missing models {missing_m}, "
                         f"metrics {missing_k}). Delete it and rerun.")

    fig_bars(df, os.path.join(OUTPUT_DIR_FIG, 'fig_clinical_period_bars.png'))


if __name__ == '__main__':
    main()