"""Profile step 2: standardized mean difference of each predictor between each cluster and all other clusters.

    d(c, f) = (mean of f in c - mean of f in the other assigned patient-months) / SD of f in the month

The SD of the month is shared by all clusters. The AUC is reported as a second, bounded measure.
A predictor is ranked only if it varies within the month; binary predictors need at least
MIN_EVENTS events and non-events. Other predictors are written to step2_suppressed_features_*.csv.
dyn_head does not receive the baseline predictors, so baseline predictors only describe who a cluster contains.
Clusters are read from profile step 1.
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from exp_config import (OUT_ROOT, PATIENT_KEY, TIME_STEP,
                        ANCHOR_LABELS, METADATA_CSV)
from config.features_config import FEATURES_CONFIG
from fusion.fusion_config import TRAIN_CSV as TRAIN_RAW_CSV

# Settings (as in profile step 1)
EMBEDDING = 'dyn_head'
SPLIT = 'train'

ANCHORS_STEP = [1, 5, 11]  # patient-months 1, 5 and 11

TOP_PER_CLUSTER = 5  # predictors shown per cluster

# Minimum number of events and non-events of a binary predictor
MIN_EVENTS = 20

MIN_GROUP_N = 20  # clusters smaller than this are flagged

# Relative SD below which a predictor is treated as constant
SD_REL_TOL = 1e-8

# Time since transplantation is constant within a month.
EXCLUDE_FEATURES = ('Vital_Transplant age (days)_Current',)

# Baseline predictors that restate a longitudinal predictor (age at transplantation and current age)
STATIC_DUPLICATES_DYNAMIC = ('Patient Age at transplant (years)',)

# Predictor lists
DATASET_VERSION, SELECTED = 'v3.7', 'selected'
_cfg = FEATURES_CONFIG[DATASET_VERSION][SELECTED]
DYNAMIC_CONT = list(_cfg['dynamic_cont'])
DYNAMIC_BINARY = list(_cfg['dynamic_binary'])
STATIC_CAT = list(_cfg['static_cat'])
STATIC_CONT = list(_cfg['static_cont'])

STEP_DIR = os.path.join(OUT_ROOT, 'cluster_profile')
STEP_TABLES = os.path.join(STEP_DIR, 'tables')
os.makedirs(STEP_TABLES, exist_ok=True)
LABELS_PARQUET = os.path.join(
    STEP_TABLES, f'step1_cluster_labels_{EMBEDDING}_{SPLIT}.parquet')

DYN_SOURCES = ['dyn_cont', 'dyn_bin']


def label_for(a):
    """Return the month label."""
    return ANCHOR_LABELS.get(a, f"M{a}")


def pooled_d(x_in, x_rest):
    """Return Cohen's d with the pooled SD, reported for reference."""
    n1, n2 = len(x_in), len(x_rest)
    if n1 < 2 or n2 < 2:
        return np.nan
    s1, s2 = x_in.var(ddof=1), x_rest.var(ddof=1)
    sp = np.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / (n1 + n2 - 2))
    if not np.isfinite(sp) or sp == 0:
        return np.nan
    return float((x_in.mean() - x_rest.mean()) / sp)


# Predictor values
def resolve_static_cat_col(meta, feature):
    """Return the decoded column of a categorical predictor if available."""
    dec = f"{feature}__decoded"
    return dec if dec in meta.columns else (feature if feature in meta.columns else None)


def build_feature_frame(keys, a, raw, meta, dyn_cont, dyn_bin,
                        stat_cont_have, stat_cat_have):
    """Return the predictor values of one month and a map column -> (label, source, kind).

    Categorical baseline predictors are expanded to one indicator per level.
    """
    dfa = (keys
           .merge(raw[raw[TIME_STEP] == a], on=[PATIENT_KEY, TIME_STEP], how='left')
           .merge(meta, on=PATIENT_KEY, how='left', suffixes=('', '_meta')))
    if len(dfa) != len(keys):
        raise SystemExit(f"{label_for(a)}: feature merge changed row count "
                         f"({len(keys)} -> {len(dfa)})")

    cols, reg = {}, {}

    for f in dyn_cont:
        cols[f] = pd.to_numeric(dfa[f], errors='coerce').values
        reg[f] = (f, 'dyn_cont', 'continuous')

    for f in dyn_bin:
        cols[f] = pd.to_numeric(dfa[f], errors='coerce').values
        reg[f] = (f, 'dyn_bin', 'binary')

    for f in stat_cont_have:
        cols[f'STAT__{f}'] = pd.to_numeric(dfa[f], errors='coerce').values
        reg[f'STAT__{f}'] = (f, 'stat_cont', 'continuous')

    for f, src_col in stat_cat_have.items():
        s = dfa[src_col]
        obs = s.notna().values
        s_str = s.astype(str).values
        for lvl in pd.unique(s.dropna().astype(str)):
            col = f'STATLVL__{f}={lvl}'
            cols[col] = np.where(obs, (s_str == str(lvl)).astype(float), np.nan)
            reg[col] = (f'{f}={lvl}', 'stat_cat', 'binary')

    return pd.DataFrame(cols, index=dfa.index), reg


# Cluster signatures
def cluster_signatures(a, frame, reg, clusters):
    """Return d, pooled d and AUC of every predictor for every cluster of one month."""
    rows = []
    uniq = sorted(int(c) for c in np.unique(clusters))

    for col, (lab, source, kind) in reg.items():
        variable = lab.split('=')[0] if (source == 'stat_cat' and '=' in lab) else lab
        v = frame[col].values.astype(float)
        fin = np.isfinite(v)
        vf = v[fin]
        n_obs = len(vf)

        # Month-level SD, shared by all clusters
        sd_anchor = float(vf.std(ddof=1)) if n_obs >= 2 else np.nan
        mean_anchor = float(vf.mean()) if n_obs else np.nan
        prev_anchor = mean_anchor if kind == 'binary' else np.nan

        n_unique = int(len(np.unique(vf))) if n_obs else 0
        rel_sd = (sd_anchor / max(abs(mean_anchor), 1e-12)
                  if np.isfinite(sd_anchor) else 0.0)
        ok_sd = bool(n_unique > 1 and np.isfinite(sd_anchor)
                     and sd_anchor > 0 and rel_sd > SD_REL_TOL)

        # Binary predictors: minimum numbers of events and non-events
        ok_events = True
        n_pos_anchor = np.nan
        if kind == 'binary':
            n_pos_anchor = float(np.nansum(vf))
            n_neg_anchor = float(n_obs - n_pos_anchor)
            ok_events = bool(n_pos_anchor >= MIN_EVENTS and n_neg_anchor >= MIN_EVENTS)

        eligible = bool(ok_sd and ok_events)

        if eligible:
            reason = ''
        elif n_unique <= 1:
            reason = 'constant_within_anchor'
        elif not np.isfinite(sd_anchor):
            reason = 'zero_or_undefined_sd'
        elif not ok_sd:
            reason = 'near_constant_within_anchor'
        else:
            reason = 'insufficient_events'

        for c in uniq:
            m = clusters == c
            x_in, x_rest = v[m], v[~m]
            fi = x_in[np.isfinite(x_in)]
            fr = x_rest[np.isfinite(x_rest)]

            mean_in = float(fi.mean()) if len(fi) else np.nan
            mean_rest = float(fr.mean()) if len(fr) else np.nan

            d = ((mean_in - mean_rest) / sd_anchor
                 if (ok_sd and np.isfinite(mean_in) and np.isfinite(mean_rest))
                 else np.nan)
            d_pool = pooled_d(fi, fr)

            # AUC: probability that a member of c ranks above a non-member
            y = m[fin]
            if y.any() and (~y).any() and len(np.unique(vf)) > 1:
                try:
                    auc = float(roc_auc_score(y, vf))
                except Exception:
                    auc = np.nan
            else:
                auc = np.nan

            # Eligibility is decided per predictor and month, so all clusters share the same predictors.
            rankable = bool(eligible and np.isfinite(d))
            thin = bool(len(fi) < MIN_GROUP_N or len(fr) < MIN_GROUP_N)

            rows.append(dict(
                anchor=a, anchor_label=label_for(a), cluster=c,
                feature=lab, variable=variable, source=source, kind=kind,
                d=d, abs_d=abs(d) if np.isfinite(d) else np.nan,
                d_pooled=d_pool,
                auc=round(auc, 4) if np.isfinite(auc) else np.nan,
                abs_auc=round(abs(auc - 0.5), 4) if np.isfinite(auc) else np.nan,
                n_pos_anchor=n_pos_anchor,
                n_pos_in=float(np.nansum(fi)) if kind == 'binary' else np.nan,
                mean_in=mean_in, mean_rest=mean_rest,
                mean_anchor=mean_anchor, sd_anchor=sd_anchor, n_unique=n_unique,
                prev_in=mean_in if kind == 'binary' else np.nan,
                prev_rest=mean_rest if kind == 'binary' else np.nan,
                prev_anchor=prev_anchor,
                rankable=rankable, suppress_reason=reason, thin_support=thin,
                n_in=int(len(fi)), n_rest=int(len(fr)),
                coverage_in=round(float(np.isfinite(x_in).mean()), 3)))

    return pd.DataFrame(rows)


def top_k(sig_a, c, k, sources=None):
    """Return the top k rankable predictors by |d|, with one level per categorical variable."""
    s = sig_a[(sig_a['cluster'] == c) & sig_a['rankable']]
    if sources is not None:
        s = s[s['source'].isin(sources)]
    return (s.sort_values(['abs_d', 'feature'], ascending=[False, True])
            .drop_duplicates('variable')
            .head(k))


def static_dynamic_correlation(frame, reg):
    """Return, for each baseline predictor, its largest |Pearson r| with any longitudinal predictor."""
    dyn = [c for c, (_, s, _) in reg.items() if s in DYN_SOURCES]
    sta = [c for c, (_, s, _) in reg.items() if str(s).startswith('stat')]
    if not dyn or not sta:
        return {}
    C = frame[dyn + sta].corr(method='pearson', numeric_only=True)
    dyn_in_C = [d for d in dyn if d in C.columns]
    out = {}
    for c in sta:
        if c in C.index:
            v = C.loc[c, dyn_in_C].abs()
            out[reg[c][0]] = float(v.max()) if v.notna().any() else np.nan
    return out


def is_dup(feature):
    """Return True if the baseline predictor restates a longitudinal one."""
    return bool(STATIC_DUPLICATES_DYNAMIC) and str(feature).startswith(STATIC_DUPLICATES_DYNAMIC)


def main():
    """Compute and save the cluster signatures of every month."""
    print(f"STEP 2 | {EMBEDDING} {SPLIT} | one-vs-rest standardized mean difference")
    print(f"denominator: anchor-level SD (shared across clusters)")
    print(f"eligibility: no feature removed by name; binaries need >= {MIN_EVENTS} "
          f"events AND >= {MIN_EVENTS} non-events at the anchor; zero-SD features "
          f"excluded; then rank by |d| (AUC reported as a type-agnostic check)")

    if not os.path.exists(LABELS_PARQUET):
        raise SystemExit(f"missing {LABELS_PARQUET} — run step 1 first")
    labels_all = pd.read_parquet(LABELS_PARQUET)
    print(f"labels: {LABELS_PARQUET} (no re-clustering here)")

    # Longitudinal predictors
    head = pd.read_csv(TRAIN_RAW_CSV, nrows=0)
    dyn_cont = [f for f in DYNAMIC_CONT if f in head.columns]
    dyn_bin = [f for f in DYNAMIC_BINARY if f in head.columns]
    missing = ([f for f in DYNAMIC_CONT if f not in head.columns]
               + [f for f in DYNAMIC_BINARY if f not in head.columns])
    if missing:
        print(f"  WARNING: {len(missing)} dynamic cols absent from the raw CSV: {missing}")

    print(f"  dynamic resolved: {len(dyn_cont)}/{len(DYNAMIC_CONT)} cont, "
          f"{len(dyn_bin)}/{len(DYNAMIC_BINARY)} binary")

    n_before = len(dyn_cont) + len(dyn_bin)
    dyn_cont = [f for f in dyn_cont if f not in EXCLUDE_FEATURES]
    dyn_bin = [f for f in dyn_bin if f not in EXCLUDE_FEATURES]
    n_excl = n_before - len(dyn_cont) - len(dyn_bin)
    if n_excl:
        print(f"  excluded by name ({n_excl}): {list(EXCLUDE_FEATURES)}")

    dyn_have = dyn_cont + dyn_bin
    raw = pd.read_csv(TRAIN_RAW_CSV, usecols=[PATIENT_KEY, TIME_STEP] + dyn_have)
    if labels_all[PATIENT_KEY].dtype != raw[PATIENT_KEY].dtype:
        raise SystemExit(
            f"{PATIENT_KEY} dtype differs: labels={labels_all[PATIENT_KEY].dtype} "
            f"raw={raw[PATIENT_KEY].dtype} — the merge would silently miss every row")

    # Baseline predictors
    meta = pd.read_csv(METADATA_CSV)
    if meta.duplicated([PATIENT_KEY]).any():
        raise SystemExit(f"duplicate {PATIENT_KEY} rows in {METADATA_CSV} — merge would fan out")
    stat_cont_have = [f for f in STATIC_CONT if f in meta.columns]
    stat_cat_have = {f: c for f, c in
                     ((x, resolve_static_cat_col(meta, x)) for x in STATIC_CAT)
                     if c is not None}

    # Report baseline predictors missing from the metadata
    stat_missing = ([f for f in STATIC_CONT if f not in meta.columns]
                    + [f for f in STATIC_CAT if resolve_static_cat_col(meta, f) is None])
    if stat_missing:
        print(f"  WARNING: {len(stat_missing)} static features absent from "
              f"{METADATA_CSV}: {stat_missing}")
    else:
        print(f"  static resolved: all {len(STATIC_CONT)} static-cont and "
              f"{len(STATIC_CAT)} static-cat present")

    overlap = (set(stat_cont_have) | set(stat_cat_have)) & set(dyn_have)
    if overlap:
        raise SystemExit(f"static/dynamic name collision: {sorted(overlap)}")

    print(f"features: {len(dyn_cont)} dyn-cont, {len(dyn_bin)} dyn-bin, "
          f"{len(stat_cont_have)} stat-cont, {len(stat_cat_have)} stat-cat\n")

    sig_all, sup_all = [], []
    for a in ANCHORS_STEP:
        lab_a = labels_all[labels_all['anchor'] == a].reset_index(drop=True)
        if lab_a.empty:
            print(f"{label_for(a)}: no labels in parquet, skipped\n")
            continue

        n_noise = int((lab_a['cluster'] == -1).sum())
        keys = (lab_a[lab_a['cluster'] >= 0][[PATIENT_KEY, TIME_STEP, 'cluster']]
                .reset_index(drop=True))
        clusters = keys['cluster'].values.astype(int)
        sizes = keys['cluster'].value_counts().sort_index()

        print(f"{label_for(a)} (days {30 * a + 1}-{30 * a + 30}): n={len(lab_a)}  clusters={len(sizes)}  "
              f"noise={n_noise} (excluded)")
        print(f"    sizes: { {int(k): int(v) for k, v in sizes.items()} }")

        frame, reg = build_feature_frame(
            keys[[PATIENT_KEY, TIME_STEP]], a, raw, meta,
            dyn_cont, dyn_bin, stat_cont_have, stat_cat_have)
        sig = cluster_signatures(a, frame, reg, clusters)
        sig['max_abs_corr_dyn'] = sig['feature'].map(static_dynamic_correlation(frame, reg))

        # Report longitudinal predictors with low coverage
        cov = (sig[sig['source'].isin(DYN_SOURCES)]
               .groupby('feature')['coverage_in'].min().sort_values())
        if len(cov) and cov.iloc[0] < 0.90:
            low = cov[cov < 0.90]
            print(f"    WARNING: {len(low)} dynamic features below 90% coverage: "
                  f"{ {k: round(v, 2) for k, v in low.head(5).items()} }")
        if bool(sig.loc[sig['rankable'], 'thin_support'].any()):
            nthin = int(sig.loc[sig['rankable'], 'thin_support'].sum())
            print(f"    NOTE: {nthin} rankable cells have a group with n < {MIN_GROUP_N}")

        # Difference between the month-SD and pooled-SD effect sizes
        cc = sig[(sig['kind'] == 'continuous') & sig['rankable']]
        if len(cc):
            print(f"    sanity: max |d - d_pooled| over continuous features = "
                  f"{float((cc['d'] - cc['d_pooled']).abs().max()):.3f}")

        # Ineligible predictors, one row per predictor
        supf = (sig[~sig['rankable']]
                .drop_duplicates('feature')[['feature', 'source', 'kind', 'prev_anchor',
                                             'n_pos_anchor', 'sd_anchor',
                                             'suppress_reason']]
                .copy())
        maxpool = sig.groupby('feature')['d_pooled'].apply(
            lambda s: float(np.nanmax(np.abs(s))) if np.isfinite(s).any() else np.nan)
        supf['max_abs_d_pooled'] = supf['feature'].map(maxpool)
        supf.insert(0, 'anchor_label', label_for(a))
        supf.insert(0, 'anchor', a)
        sup_all.append(supf)

        dyn_sup = supf[supf['source'].isin(DYN_SOURCES)]
        stat_sup = supf[~supf['source'].isin(DYN_SOURCES)]
        n_dyn_total = len(dyn_cont) + len(dyn_bin)
        print(f"    ineligible: {len(dyn_sup)}/{n_dyn_total} dynamic features, "
              f"{len(stat_sup)} static levels")
        for _, r in dyn_sup.sort_values('max_abs_d_pooled', ascending=False).iterrows():
            pv, npos = r['prev_anchor'], r['n_pos_anchor']
            pv_s = f"prev={pv:.4f}" if np.isfinite(pv) else "prev=   n/a"
            np_s = f"n_pos={int(npos):>5}" if np.isfinite(npos) else "n_pos=  n/a"
            dp = r['max_abs_d_pooled']
            dp_s = f"old|d|={dp:.2f}" if np.isfinite(dp) else "old|d|=  n/a"
            print(f"        {str(r['feature'])[:40]:<40} {pv_s}  {np_s}  "
                  f"{dp_s}  ({r['suppress_reason']})")
        if len(dyn_sup) == 0:
            print("        (none)")

        print(f"    top-{TOP_PER_CLUSTER} DYNAMIC per cluster:")
        for c in sorted(sig['cluster'].unique()):
            s = top_k(sig, c, TOP_PER_CLUSTER, sources=DYN_SOURCES)
            tags = "  ".join(
                f"{r['feature'][:26]}(d={r['d']:+.2f},auc={r['auc']:.2f},"
                f"cov={r['coverage_in']:.2f})" for _, r in s.iterrows())
            print(f"      c{c:<2} n={int(sizes.get(c, 0)):>5}: {tags}")

        print(f"    top-{TOP_PER_CLUSTER} ALL FEATURES per cluster "
              f"(dynamic + static ranked together; † = restates a dynamic "
              f"variable; r = max |corr| of a static feature with any dynamic one):")
        for c in sorted(sig['cluster'].unique()):
            s = top_k(sig, c, TOP_PER_CLUSTER)
            parts = []
            for _, r in s.iterrows():
                tier = 'S' if str(r['source']).startswith('stat') else 'D'
                dup = '†' if is_dup(r['feature']) else ''
                rr = r.get('max_abs_corr_dyn', np.nan)
                corr = f",r={rr:.2f}" if (tier == 'S' and np.isfinite(rr)) else ''
                parts.append(f"{r['feature'][:26]}{dup}[{tier}]"
                             f"(d={r['d']:+.2f},auc={r['auc']:.2f}{corr})")
            print(f"      c{c:<2}: {'  '.join(parts)}")

        # Overlap of the top predictors by |d| and by AUC
        agree = []
        for c in sorted(sig['cluster'].unique()):
            by_d = set(top_k(sig, c, TOP_PER_CLUSTER)['feature'])
            s_all = sig[(sig['cluster'] == c) & sig['rankable']]
            by_auc = set(s_all.sort_values('abs_auc', ascending=False)
                         .drop_duplicates('variable')
                         .head(TOP_PER_CLUSTER)['feature'])
            agree.append(len(by_d & by_auc))
        print(f"    d-vs-AUC top-{TOP_PER_CLUSTER} overlap per cluster: {agree} "
              f"(out of {TOP_PER_CLUSTER})")

        # Clusters with a baseline predictor (not a restatement) among their top predictors
        n_any, n_stat_hits = 0, 0
        for c in sorted(sig['cluster'].unique()):
            st = top_k(sig, c, TOP_PER_CLUSTER)
            st = st[st['source'].str.startswith('stat')]
            real = st[~st['feature'].map(is_dup)]
            n_stat_hits += len(real)
            n_any += (len(real) > 0)
        n_rank_stat = int(sig[sig['rankable'] & sig['source'].str.startswith('stat')]
                          ['feature'].nunique())
        n_rank_dyn = int(sig[sig['rankable'] & sig['source'].isin(DYN_SOURCES)]
                         ['feature'].nunique())
        print(f"    rankable feature set: {n_rank_dyn} dynamic + {n_rank_stat} static "
              f"levels (identical for every cluster at this anchor)")
        print(f"    -> {n_any}/{len(sizes)} clusters have a non-duplicate STATIC "
              f"feature in top-{TOP_PER_CLUSTER} ({n_stat_hits} such cells)")

        sig_all.append(sig)
        print()

    sig = pd.concat(sig_all, ignore_index=True)
    sup = pd.concat(sup_all, ignore_index=True)
    p_sig = os.path.join(STEP_TABLES, f'step2_cluster_signatures_{EMBEDDING}_{SPLIT}.csv')
    p_sup = os.path.join(STEP_TABLES, f'step2_suppressed_features_{EMBEDDING}_{SPLIT}.csv')
    sig.to_csv(p_sig, index=False)
    sup.sort_values(['anchor', 'max_abs_d_pooled'],
                    ascending=[True, False]).to_csv(p_sup, index=False)
    print(f"saved:\n  {p_sig}\n  {p_sup}")
    print(f"  rows={len(sig)}  rankable={int(sig['rankable'].sum())}  "
          f"ineligible={int((~sig['rankable']).sum())}")


if __name__ == '__main__':
    main()