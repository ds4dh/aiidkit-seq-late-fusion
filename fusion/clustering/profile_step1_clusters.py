"""Profile step 1: cluster the training patient-months at months 1, 5 and 11 with the selected setting.

Pipeline: training scaler and live_mask, UMAP (16 dimensions, 30 neighbours, min_dist 0),
HDBSCAN (min_cluster_size 90, min_samples 12, eom), seed 42.
The setting was selected by step3_sweep_and_rank.py.
For each cluster, the infection rate in the next 30 days (with Wilson interval) and the mean calibrated risk are reported.
The silhouette coefficient (UMAP space and standardized space) and DBCV (standardized space) are reported per month.

The cluster labels written here are used by profile steps 2 and 3.
"""
import os
import warnings

import numpy as np
import pandas as pd
import joblib
from scipy.special import expit
from sklearn.metrics import silhouette_score

import umap
import hdbscan
from hdbscan.validity import validity_index

from exp_config import (OUT_HIDDEN, OUT_REF, OUT_ROOT,
                        PATIENT_KEY, TIME_STEP,
                        ANCHOR_LABELS, EMB_DIMS,
                        PRED_TRAIN, PRED_VAL)

warnings.filterwarnings(
    'ignore',
    message=r'n_jobs value .* overridden to 1 by setting random_state',
    category=UserWarning,
)

# Settings
EMBEDDING = 'dyn_head'
SPLIT = 'train'
ANCHORS_STEP = [1, 5, 11]  # patient-months 1, 5 and 11; outcome windows days 31-60, 151-180 and 331-360

# Setting selected by step3_sweep_and_rank.py
UMAP_NCOMP, UMAP_NN, UMAP_MINDIST = 16, 30, 0.0
MCS, MIN_SAMPLES = 90, 12
SEED = 42
MIN_ROWS = 10 * MCS  # inclusion rule fixed in advance: n >= 10 * min_cluster_size

APPLY_CALIBRATION = True
PLATT_CACHE = os.path.join(OUT_REF, 'platt_Late-Gated_h64_seed42.json')

EMB_COLS = [f'{EMBEDDING}_{i}' for i in range(EMB_DIMS[EMBEDDING])]

STEP_DIR = os.path.join(OUT_ROOT, 'cluster_profile')
STEP_TABLES = os.path.join(STEP_DIR, 'tables')

for _d in (STEP_DIR, STEP_TABLES):
    os.makedirs(_d, exist_ok=True)


def label_for(a):
    """Return the month label."""
    return ANCHOR_LABELS.get(a, f"M{a}")


def _fmt(v):
    """Format a number, or 'nan'."""
    return f"{v:.4f}" if np.isfinite(v) else "nan"


def fit_platt():
    """Return Platt parameters fitted on the validation predictions of this model (seed 42).

    Used only to describe cluster risk; it does not affect cluster membership.
    """
    import json
    from sklearn.linear_model import LogisticRegression
    if os.path.exists(PLATT_CACHE):
        with open(PLATT_CACHE) as f:
            p = json.load(f)
        print(f"  platt (cached): a={_fmt(p['a'])} b={_fmt(p['b'])}")
        return p['a'], p['b']

    v = pd.read_csv(PRED_VAL)
    y = v['y_true'].values.astype(int)
    q = np.clip(v['y_prob'].values.astype(np.float64), 1e-6, 1 - 1e-6)
    z = np.log(q / (1 - q)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver='lbfgs', max_iter=1000).fit(z, y)
    a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    with open(PLATT_CACHE, 'w') as f:
        json.dump({'a': a, 'b': b, 'source': os.path.basename(PRED_VAL),
                   'n_val': int(len(v))}, f, indent=2)
    print(f"  platt fitted on val: a={a:.4f} b={b:.4f}")
    return a, b


def platt_calibrate(raw, a, b):
    """Apply Platt scaling."""
    p = np.clip(np.asarray(raw, dtype=np.float64), 1e-6, 1 - 1e-6)
    return expit(a * np.log(p / (1 - p)) + b)


def load_risk():
    """Return the (calibrated) training predictions per patient-month."""
    if not os.path.exists(PRED_TRAIN):
        raise SystemExit(f"no train risk CSV at {PRED_TRAIN}")
    r = pd.read_csv(PRED_TRAIN)
    pc = next((c for c in ('y_prob', 'prob', 'risk', 'p', 'pred') if c in r.columns), None)
    if pc is None:
        raise ValueError(f"no probability column in {PRED_TRAIN}; columns={list(r.columns)}")
    r = r[[PATIENT_KEY, TIME_STEP, pc]].rename(columns={pc: 'y_prob'})
    # Duplicate patient-months would inflate the cluster sizes.
    if r.duplicated([PATIENT_KEY, TIME_STEP]).any():
        n_dup = int(r.duplicated([PATIENT_KEY, TIME_STEP]).sum())
        raise SystemExit(f"{n_dup} duplicate ({PATIENT_KEY}, {TIME_STEP}) rows in {PRED_TRAIN}")
    if APPLY_CALIBRATION:
        _a, _b = fit_platt()
        r['y_prob'] = platt_calibrate(r['y_prob'].values, _a, _b)
    return r


def load_scaled():
    """Return the standardized training embeddings restricted to live dimensions."""
    df = pd.read_parquet(os.path.join(OUT_HIDDEN, f'{SPLIT}_{EMBEDDING}.parquet'))
    df = df[df['label'].isin([0, 1])].reset_index(drop=True)
    if df.duplicated([PATIENT_KEY, TIME_STEP]).any():
        raise SystemExit(f"duplicate ({PATIENT_KEY}, {TIME_STEP}) rows in the embedding table")
    ref = joblib.load(os.path.join(OUT_REF, f'reference_{EMBEDDING}.joblib'))
    Z = ref['scaler'].transform(df[EMB_COLS].values.astype(np.float32))[:, ref['live_mask']]
    live_cols = [c for c, keep in zip(EMB_COLS, ref['live_mask']) if keep]

    return pd.concat([df.drop(columns=EMB_COLS), pd.DataFrame(Z, columns=live_cols)], axis=1), live_cols


# Clustering of one month
def run_pipeline(Xs):
    """Return HDBSCAN labels and the silhouette coefficient in the 16-D UMAP space (unassigned points excluded)."""
    mapper = umap.UMAP(n_components=UMAP_NCOMP,
                       n_neighbors=min(UMAP_NN, len(Xs) - 1),
                       min_dist=UMAP_MINDIST, metric='euclidean',
                       random_state=SEED)
    Z = mapper.fit_transform(Xs)
    cl = hdbscan.HDBSCAN(min_cluster_size=MCS, min_samples=MIN_SAMPLES,
                         metric='euclidean', cluster_selection_method='eom')
    labels = cl.fit_predict(Z)

    m = labels >= 0

    if m.sum() > 1 and len(np.unique(labels[m])) >= 2:
        sil = float(silhouette_score(Z[m], labels[m], metric='euclidean'))
    else:
        sil = np.nan

    return labels, sil


def display_2d(Xs):
    """Return a 2-D UMAP used only for display."""
    mapper = umap.UMAP(n_components=2,
                       n_neighbors=min(UMAP_NN, len(Xs) - 1),
                       min_dist=UMAP_MINDIST, metric='euclidean',
                       random_state=SEED)
    return mapper.fit_transform(Xs)


def frozen_validity(Xs, labels):
    """Return DBCV in the standardized space without unassigned points, or nan if fewer than 2 clusters."""
    m = labels >= 0
    if m.sum() < 2:
        return np.nan
    y = labels[m]
    uniq = np.unique(y)
    if len(uniq) < 2:
        return np.nan
    remap = {c: i for i, c in enumerate(uniq)}
    y = np.array([remap[c] for c in y], dtype=np.int64)
    try:
        return float(validity_index(Xs[m].astype(np.float64), y, metric='euclidean'))
    except Exception:
        return np.nan


def wilson_ci(k, n, z=1.96):
    """Return the Wilson 95% interval of k events in n."""
    if n == 0:
        return (np.nan, np.nan)
    phat = k / n
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = (z * np.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n))) / denom
    return (center - half, center + half)


def main():
    """Cluster each month and save the labels, profiles and month summaries."""
    print(f"STEP 1 | embedding={EMBEDDING}  split={SPLIT}  seed={SEED}")
    print(f"pipeline: scaler -> UMAP({UMAP_NCOMP}D, nn={UMAP_NN}, min_dist={UMAP_MINDIST}) "
          f"-> HDBSCAN(mcs={MCS}, ms={MIN_SAMPLES}, eom, euclidean)")
    print(f"anchors: {[label_for(a) for a in ANCHORS_STEP]}\n")

    df, live_cols = load_scaled()
    risk = load_risk()

    prof_rows, anchor_rows, label_rows = [], [], []

    for a in ANCHORS_STEP:
        sub = df[df[TIME_STEP] == a].reset_index(drop=True)
        n_anchor = len(sub)
        if n_anchor < MIN_ROWS:
            print(f"{label_for(a)} (days {30*a+1}-{30*a+30}): n={n_anchor} < {MIN_ROWS}, skipped\n")
            continue

        Xs = sub[live_cols].values.astype(np.float32)
        labels, sil_umap = run_pipeline(Xs)
        dbcv_frozen = frozen_validity(Xs, labels)
        m = labels >= 0
        sil_frozen = (float(silhouette_score(Xs[m], labels[m], metric='euclidean'))
                      if m.sum() > 1 and len(np.unique(labels[m])) >= 2 else np.nan)

        sub = sub.assign(cluster=labels)
        merged = sub.merge(risk, on=[PATIENT_KEY, TIME_STEP], how='left')

        # The merge must not change the number of rows.
        assert len(merged) == n_anchor, \
            f"{label_for(a)}: merge changed n ({n_anchor} -> {len(merged)})"
        # The display coordinates are attached by position, so the merge must keep the row order.
        assert merged[[PATIENT_KEY, TIME_STEP]].reset_index(drop=True).equals(
            sub[[PATIENT_KEY, TIME_STEP]].reset_index(drop=True)), \
            f"{label_for(a)}: risk merge reordered rows; display coords misaligned"
        assert merged['y_prob'].notna().all(), \
            f"{label_for(a)}: {int(merged['y_prob'].isna().sum())} rows without a risk score"

        n_clusters = int(labels.max() + 1) if labels.max() >= 0 else 0
        n_noise = int((labels == -1).sum())

        print(f"{label_for(a)} (days {30*a+1}-{30*a+30}): n={n_anchor}  "
              f"clusters={n_clusters}  noise={n_noise}")
        _sd = Xs.std(axis=0, ddof=1)
        print(f"    within-anchor SD of scaled dims: median={np.median(_sd):.3f}  "
              f"p5={np.percentile(_sd, 5):.3f}  p95={np.percentile(_sd, 95):.3f}")
        print(f"    DBCV (validity_index, frozen {Xs.shape[1]}D live) = {_fmt(dbcv_frozen)}")
        print(f"    silhouette (UMAP-{UMAP_NCOMP}D, noise excluded) = {_fmt(sil_umap)}")
        print(f"    silhouette (frozen {Xs.shape[1]}D live, noise excluded) = {_fmt(sil_frozen)}")

        # Reference values of the month, from assigned patient-months only
        assigned = merged[merged['cluster'] >= 0]
        anchor_risk = float(assigned['y_prob'].mean())
        anchor_rate = float((assigned['label'] == 1).mean())
        anchor_rate_all = float((merged['label'] == 1).mean())
        print(f"    anchor reference (assigned n={len(assigned)}): "
              f"inf_rate={anchor_rate:.4f}  mean_cal_risk={anchor_risk:.4f}"
              f"   [all rows incl. noise: {anchor_rate_all:.4f}]")

        for c in sorted(merged['cluster'].unique()):
            g = merged[merged['cluster'] == c]
            n = len(g)
            n_pos = int((g['label'] == 1).sum())
            rate = n_pos / n
            lo, hi = wilson_ci(n_pos, n)
            mean_risk = float(g['y_prob'].mean())
            is_noise = (c == -1)
            tag = ' [noise]' if is_noise else ''
            rr_risk = mean_risk / anchor_risk if anchor_risk > 0 else np.nan
            rr_rate = rate / anchor_rate if anchor_rate > 0 else np.nan
            print(f"    cluster {c:>2}{tag}: n={n:>5}  "
                  f"inf={rate:6.3f} [{lo:.3f},{hi:.3f}] (x{rr_rate:4.2f})  "
                  f"risk={mean_risk:7.4f} (x{rr_risk:4.2f})")

            prof_rows.append(dict(
                anchor=a, anchor_label=label_for(a), cluster=int(c), is_noise=is_noise,
                n=n, n_pos=n_pos, inf_rate=round(rate, 4),
                wilson_lo=round(lo, 4), wilson_hi=round(hi, 4),
                mean_cal_risk=round(mean_risk, 4) if not np.isnan(mean_risk) else np.nan,
                # Ratios to the month reference, because absolute risk differences are small
                risk_ratio_vs_anchor=round(mean_risk / anchor_risk, 3)
                if not np.isnan(mean_risk) else np.nan,
                rate_ratio_vs_anchor=round(rate / anchor_rate, 3) if anchor_rate > 0 else np.nan))

        keep = [PATIENT_KEY, TIME_STEP, 'label', 'cluster']
        lab = merged[keep].assign(anchor=a, anchor_label=label_for(a))

        D = display_2d(Xs)
        assert len(D) == len(lab), f"{label_for(a)}: display_2d length mismatch"
        lab['display_x'], lab['display_y'] = D[:, 0], D[:, 1]
        label_rows.append(lab)

        anchor_rows.append(dict(
            anchor=a, anchor_label=label_for(a), n=n_anchor,
            n_clusters=n_clusters, n_noise=n_noise,
            noise_frac=round(n_noise / n_anchor, 4),
            anchor_inf_rate=round(anchor_rate, 4),  # assigned patient-months only
            anchor_inf_rate_all=round(anchor_rate_all, 4),  # including unassigned patient-months
            anchor_mean_cal_risk=round(anchor_risk, 4),
            silhouette_umap16=round(sil_umap, 4) if not np.isnan(sil_umap) else np.nan,
            dbcv_frozen=round(dbcv_frozen, 4) if not np.isnan(dbcv_frozen) else np.nan,
            silhouette_frozen=round(sil_frozen, 4) if not np.isnan(sil_frozen) else np.nan))
        print()

    if not label_rows:
        raise SystemExit(f"No anchor reached MIN_ROWS={MIN_ROWS}; nothing written.")

    prof = pd.DataFrame(prof_rows)
    summ = pd.DataFrame(anchor_rows)
    labs = pd.concat(label_rows, ignore_index=True)

    assert not labs.duplicated([PATIENT_KEY, TIME_STEP, 'anchor']).any(), \
        "duplicate (patient, time_step, anchor) in the labels parquet"

    p_prof = os.path.join(STEP_TABLES, f'step1_cluster_profile_{EMBEDDING}_{SPLIT}.csv')
    p_summ = os.path.join(STEP_TABLES, f'step1_anchor_summary_{EMBEDDING}_{SPLIT}.csv')
    p_lab = os.path.join(STEP_TABLES, f'step1_cluster_labels_{EMBEDDING}_{SPLIT}.parquet')
    prof.to_csv(p_prof, index=False)
    summ.to_csv(p_summ, index=False)
    labs.to_parquet(p_lab, index=False)
    print(f"saved:\n  {p_prof}\n  {p_summ}\n  {p_lab}  ")


if __name__ == '__main__':
    main()