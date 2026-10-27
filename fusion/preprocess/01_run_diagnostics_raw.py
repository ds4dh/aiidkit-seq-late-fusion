"""Diagnostics of the raw splits, used to choose the settings in config/preprocess_config.py.

The script only prints; nothing is written.
  A1.  Schema and column consistency across splits
  A2.  Label distribution and censoring
  A3.  Time axis, sequence lengths and positive rate by year
  A4.  Label alignment with the next window
  A5.  Missing-value codes
  A6.  Static categorical predictors: missing values and distributions
  A7.  Static predictors that vary within a patient
  A8.  Ordinal static predictors: frequency of the code -1
  A9.  Longitudinal continuous predictors: missing values after carry-forward
  A10. Outliers
  A11. Longitudinal binary predictors: missing values and positive rates
  A12. Values outside the plausible ranges
  A13. Pre-transplant window and time to the first post-transplant measurement
  A14. Codes of the nominal static predictors
  A15. Configured predictors against the raw columns

Run: python 01_run_diagnostics_raw.py
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..')))
sys.path.insert(0, HERE)

from config import preprocess_config as CFG
from config import features_v37 as F37
from _common import (section, subsection, load_raw_splits, all_features,
                     per_patient_static)

CENSOR_SENTINEL = -100


def _label_col(flists):
    return next((c for c in flists['meta'] if c.startswith('label_')), None)


def a1_schema(splits):
    subsection("A1. Schema, dtypes, cross-split consistency")
    df = splits['train']
    print(f"    dtype counts: {dict(df.dtypes.astype(str).value_counts())}")
    print(f"    patientkey dtype: {df['patientkey'].dtype}   "
          f"examples: {list(df['patientkey'].unique()[:3])}")
    n_int8 = int((df.dtypes == 'int8').sum())
    print(f"    int8 columns: {n_int8}  (these become int64 on a bare CSV round-trip;"
          f" read back with dtype=features_v37.load_dtypes())")

    base = list(df.columns)
    for name in ('validation', 'test'):
        if name not in splits:
            continue
        other = list(splits[name].columns)
        if base == other:
            print(f"    train vs {name}: identical columns and order")
        else:
            print(f"    train vs {name}: DIFFER")
            only_t, only_o = set(base) - set(other), set(other) - set(base)
            if only_t:
                print(f"      only in train: {sorted(only_t)}")
            if only_o:
                print(f"      only in {name}: {sorted(only_o)}")


def a2_label(splits, label):
    subsection(f"A2. Label '{label}' and {CENSOR_SENTINEL} censoring")
    if label is None:
        print("    No label column in V37_META — skipped.")
        return
    for stage, df in splits.items():
        if label not in df.columns:
            print(f"    {stage}: LABEL NOT PRESENT")
            continue
        d = df.sort_values(['patientkey', 'time_step'])
        vc = d[label].value_counts().to_dict()
        cens = d[label] == CENSOR_SENTINEL
        n_cens = int(cens.sum())
        n_cens_last = int((d.groupby('patientkey').tail(1)[label] == CENSOR_SENTINEL).sum())

        # censored time steps should form one block at the end
        n_not_tail = 0
        for _, g in d.assign(_c=cens).groupby('patientkey'):
            v = g['_c'].values
            if v.any() and not v[np.argmax(v):].all():
                n_not_tail += 1

        valid = d[d[label].isin([0, 1])][label]
        pos_rate = 100.0 * valid.mean() if len(valid) else float('nan')
        pw = (valid == 0).sum() / max((valid == 1).sum(), 1) if len(valid) else float('nan')

        print(f"    {stage}: {vc}")
        print(f"      censored rows={n_cens}  of which final-row={n_cens_last}")
        print(f"      positive rate (valid rows only)={pos_rate:.2f}%   pos_weight={pw:.1f}")
        if n_not_tail:
            print(f"      WARNING: {n_not_tail} patient(s) have censoring that is NOT a "
                  f"clean tail -> the masking assumption in train.py is broken")
        other = set(int(v) for v in vc) - {0, 1, CENSOR_SENTINEL}
        if other:
            print(f"      WARNING: unexpected label values {sorted(other)}")


def a3_time(splits):
    subsection("A3. Time axis")
    df = splits['train'].sort_values(['patientkey', 'time_step'])

    if 'obs_end_days' in df.columns:
        agree = (df['obs_end_days'] == df['time_step'] * 30).mean()
        print(f"    obs_end_days == time_step*30 on {100 * agree:.1f}% of rows")
        if agree < 1.0:
            print("      WARNING: the two time columns disagree; 02 uses obs_end_days "
                  "for the pre-Tx split and time_step for ffill ordering")
        print(f"    time_step   range: {df.time_step.min()} .. {df.time_step.max()}")
        print(f"    obs_end_days range: {df.obs_end_days.min()} .. {df.obs_end_days.max()}")
        first = df.groupby('patientkey').head(1)
        print(f"    first-row obs_end_days values: {sorted(first.obs_end_days.unique())[:5]}")
        n_pre = int((df['obs_end_days'] <= 0).sum())
        n_pre_pat = df.loc[df['obs_end_days'] <= 0, 'patientkey'].nunique()
        print(f"    pre-transplant rows (obs_end_days <= 0): {n_pre} "
              f"across {n_pre_pat} of {df.patientkey.nunique()} patients")
        if n_pre_pat != df.patientkey.nunique():
            print("      NOTE: not every patient has a pre-transplant row; "
                  "pretx_* statics will be train-median filled for the rest")

    sl = df.groupby('patientkey').size()
    print(f"    sequence length: min={sl.min()} mean={sl.mean():.1f} max={sl.max()}   "
          f"n_patients={len(sl)}")
    for cap in (60, 133, 215):
        over = int((sl > cap).sum())
        lost = int((df.groupby('patientkey').cumcount() >= cap).sum())
        print(f"      MAX_SEQ_LEN={cap}: {over} patient(s) truncated, "
              f"{lost} rows lost ({100.0 * lost / len(df):.1f}%)")

    gaps = df.groupby('patientkey')['time_step'].apply(
        lambda s: int((s.diff().dropna() != 1).sum()))
    n_gap = int((gaps > 0).sum())
    print(f"    patients with non-contiguous time_step: {n_gap}")
    if n_gap:
        print("      WARNING: ffill and the _dt channel both assume contiguous windows")


def a3b_positive_rate_by_year(splits, label):
    if label is None or label not in splits['train'].columns:
        return
    df = splits['train']
    m = df[df[label].isin([0, 1])].copy()
    m['yr'] = (m['obs_end_days'] // 360 if 'obs_end_days' in m.columns
               else m['time_step'] // 12)
    g = m.groupby('yr')[label].agg(['mean', 'size']).head(8)
    print("    positive rate by year since transplant:")
    for yr, row in g.iterrows():
        print(f"      year {int(yr)}: {100 * row['mean']:.2f}%  (n={int(row['size'])})")


def a4_alignment(splits, label):
    subsection("A4. Label alignment — is the label the NEXT window?")
    df = splits['train'].sort_values(['patientkey', 'time_step']).copy()
    if label is None or 'Inf_Bacteria_Last30d' not in df.columns or label not in df.columns:
        print("    (skipped — needs Inf_Bacteria_Last30d and the label)")
        return
    df['nxt'] = df.groupby('patientkey')['Inf_Bacteria_Last30d'].shift(-1)
    v = df[df[label].isin([0, 1])]
    same = (v[label] == v['Inf_Bacteria_Last30d']).mean()
    n = v.dropna(subset=['nxt'])
    fut = (n[label] == n['nxt']).mean()
    print(f"    label_t == Inf_Bacteria_t      : {100 * same:.2f}%")
    print(f"    label_t == Inf_Bacteria_(t+1)  : {100 * fut:.2f}%")
    if fut > same:
        print("    OK — the label is the next window, so Inf_Bacteria_t is history, "
              "not leakage")
    else:
        print("    WARNING — the label looks concurrent with Inf_Bacteria_t; investigate "
              "before training")


def a5_sentinels(splits):
    subsection("A5. Missing-value sentinels")
    df = splits['train']
    num = df.select_dtypes(include=[np.number])

    n_legacy = int((num == CFG.RAW_MISSING_SENTINEL).sum().sum())
    print(f"    {CFG.RAW_MISSING_SENTINEL} (legacy guard) anywhere: {n_legacy}")

    neg1 = (num == CFG.STATIC_MISSING_CODE).sum()
    neg1 = neg1[neg1 > 0].sort_values(ascending=False)
    nominal = set(F37.V37_STATIC_NOMINAL)
    ordinal = set(F37.V37_STATIC_ORDINAL)
    print(f"    {CFG.STATIC_MISSING_CODE} (static missing code) in {len(neg1)} column(s):")
    for c, n in neg1.items():
        if c in nominal:
            tag = "nominal  -> explicit missing level"
        elif c in ordinal:
            tag = "ordinal  -> NaN + _missing flag"
        else:
            tag = "UNHANDLED — not nominal, not ordinal; -1 will survive as a value"
        print(f"      {c:<48} {n:>7} rows ({100.0 * n / len(df):>5.1f}%)  {tag}")


def a6_static_cat(df, static_cat):
    subsection("A6. Static categorical — NaN and distributions (one row per patient)")
    df_s = per_patient_static(df)
    n = len(df_s)
    for col in static_cat:
        if col not in df.columns:
            print(f"    MISSING FROM DATA: {col}")
            continue
        n_nan = int(df_s[col].isna().sum())
        pct_nan = 100.0 * n_nan / n
        n_uniq = int(df_s[col].nunique(dropna=True))
        if df_s[col].notna().any():
            mode_val = df_s[col].mode().iloc[0]
            mode_pct = 100.0 * (df_s[col] == mode_val).sum() / n
        else:
            mode_val, mode_pct = None, 0.0

        flags = []
        if pct_nan > CFG.DIAG_CAT_NAN_PCT_WARN:
            flags.append("HIGH NaN")
        if pct_nan > 0 and mode_pct < CFG.DIAG_CAT_MODE_PCT_WARN:
            flags.append("BALANCED (mode not dominant)")
        flag = f"  [{', '.join(flags)}]" if flags else ""
        print(f"    {col:<48} NaN {n_nan:>4}/{n} ({pct_nan:>4.1f}%) | "
              f"uniq {n_uniq:>2} | mode {mode_val} ({mode_pct:.1f}%){flag}")


def a7_static_consistency(df, flists):
    subsection("A7. Static columns that vary within a patient")
    statics = flists['static_cat'] + flists['static_cont']
    bad = [(c, int(df.groupby('patientkey')[c].nunique(dropna=True).gt(1).sum()))
           for c in statics if c in df.columns]
    bad = [(c, n) for c, n in bad if n]
    if not bad:
        print(f"    All {len(statics)} configured static columns are constant per patient.")
        return
    stab = set(CFG.STABILIZE_STATIC_FEATURES)
    for c, n in bad:
        tag = "handled by STABILIZE_STATIC_FEATURES" if c in stab \
              else "NOT handled — add to STABILIZE_STATIC_FEATURES"
        print(f"    {c:<48} varies in {n:>4} patient(s)   {tag}")


def a8_ordinals(df):
    subsection("A8. Ordinal statics — how much of the value is the -1 code")
    df_s = per_patient_static(df)
    for c in CFG.ORDINAL_STATIC_FEATURES:
        if c not in df.columns:
            print(f"    MISSING FROM DATA: {c}")
            continue
        v = df_s[c]
        n_code = int((v == CFG.STATIC_MISSING_CODE).sum())
        n_nan = int(v.isna().sum())
        pct = 100.0 * (n_code + n_nan) / len(df_s)
        real = v[(v != CFG.STATIC_MISSING_CODE) & v.notna()]
        rng = f"{real.min():g}..{real.max():g}" if len(real) else "n/a"
        flag = "  <<< mostly missing" if pct > 30 else ""
        print(f"    {c:<48} missing {pct:>5.1f}% of patients "
              f"(-1: {n_code}, NaN: {n_nan}) | real range {rng}{flag}")


def a9_dyn_cont_ffill(df, dyn_cont):
    subsection("A9. Dynamic continuous — NaN after forward-fill")
    print("    Mirrors 02_run_preprocess. Features marked * are in PRETX_FFILL_BLOCK:")
    print("    the pre-transplant row is not an ffill source for them, so more NaN")
    print("    survive here and fall through to the global train mean.\n")

    present = [c for c in dyn_cont if c in df.columns]
    d = df[['patientkey', 'time_step', 'obs_end_days'] + present].copy()
    d = d.sort_values(['patientkey', 'time_step']).reset_index(drop=True)
    n_rows = len(d)
    nan_before = d[present].isna().sum()

    blocked = [c for c in present if c in CFG.PRETX_FFILL_BLOCK]
    for c in blocked:
        d.loc[d['obs_end_days'] <= 0, c] = np.nan
    d[present] = d.groupby('patientkey')[present].ffill()
    nan_after = d[present].isna().sum()

    n_pat = df['patientkey'].nunique()
    print(f"    {'Feature':<52} {'rawNaN':>8} {'postFF':>8} {'allNaN pts':>11}")
    print(f"    {'-' * 52} {'-' * 8} {'-' * 8} {'-' * 11}")
    for c in present:
        raw = 100.0 * nan_before[c] / n_rows
        post = 100.0 * nan_after[c] / n_rows
        all_nan = int(df.groupby('patientkey')[c].apply(lambda s: s.isna().all()).sum())
        flag = "  HIGH" if post > 20 else (
            "  WARN" if post > CFG.DIAG_DYN_NAN_AFTER_FFILL_PCT_WARN else "")
        sparse = c in F37.V37_DYN_CONT_SPARSE
        mark = ('*' if c in blocked else ' ') + ('s' if sparse else ' ')
        print(f"    {mark}{c[:50]:<50} {raw:>7.1f}% {post:>7.1f}% "
              f"{all_nan:>5}/{n_pat}{flag}")
    print("\n    's' = in V37_DYN_CONT_SPARSE (gets _monitored and _dt channels).")
    print("    A high raw-NaN feature WITHOUT 's' is imputed with no trace of the")
    print("    missingness — either add it to V37_DYN_CONT_SPARSE or drop it.")

    unmarked = [c for c in present
                if c not in F37.V37_DYN_CONT_SPARSE
                and 100.0 * nan_before[c] / n_rows > 50]
    if unmarked:
        print(f"\n    >>> {len(unmarked)} feature(s) over 50% NaN and NOT sparse-marked:")
        for c in unmarked:
            print(f"          {c}")


def a10_outliers(df, dyn_cont, static_cont):
    subsection("A10. Continuous features — outlier summary")
    print(f"    {'Feature':<52} {'Min':>10} {'P1':>10} {'Median':>10} "
          f"{'P99.9':>10} {'Max':>10}")
    print(f"    {'-' * 52} {'-' * 10} {'-' * 10} {'-' * 10} {'-' * 10} {'-' * 10}")
    logs = set(CFG.LOG_TRANSFORM_FEATURES)
    for col in dyn_cont + static_cont:
        if col not in df.columns:
            continue
        vals = df[col].dropna()
        if not len(vals):
            continue
        p = vals.quantile([0, 0.01, 0.5, 0.999, 1.0])
        skewed = p[1.0] > 3 * p[0.999] and p[0.999] > 0
        flag = ""
        if skewed:
            flag = "  EXTREME (already log1p)" if col in logs else "  EXTREME -> consider LOG_TRANSFORM_FEATURES"
        print(f"    {col[:52]:<52} {p[0]:>10.1f} {p[0.01]:>10.1f} {p[0.5]:>10.1f} "
              f"{p[0.999]:>10.1f} {p[1.0]:>10.1f}{flag}")


def a11_dyn_bin(df, dyn_bin):
    subsection("A11. Dynamic binary — NaN and low positive rates")
    n_rows = len(df)
    flagged = False
    for col in dyn_bin:
        if col not in df.columns:
            print(f"    MISSING FROM DATA: {col}")
            flagged = True
            continue
        n_nan = int(df[col].isna().sum())
        rate = 100.0 * df[col].mean()
        uniq = sorted(df[col].dropna().unique().tolist())
        issues = []
        if n_nan:
            issues.append(f"NaN={n_nan} ({100.0 * n_nan / n_rows:.1f}%)")
        if rate < CFG.DIAG_LOW_VAR_BIN_PCT:
            issues.append(f"positive={rate:.2f}%")
        if uniq not in ([0, 1], [0], [1], [0.0, 1.0], [0.0], [1.0]):
            issues.append(f"NOT 0/1: {uniq[:6]}")
        if issues:
            print(f"    {col:<52} {' | '.join(issues)}")
            flagged = True
    if not flagged:
        print("    All dynamic binaries are clean 0/1 with no NaN and >1% positive.")


def a12_plausibility(df, dyn_cont, static_cont):
    subsection("A12. Plausible-range audit (values outside bounds are CLIPPED)")

    def audit(data, features, ranges, title):
        print(f"\n    --- {title} ---")
        any_issue = False
        for col in features:
            if col not in data.columns:
                continue
            vals = data[col].dropna()
            if not len(vals):
                continue
            bounds = ranges.get(col)
            if bounds is None:
                print(f"    {col}: NO RANGE DEFINED "
                      f"(observed {vals.min():g} .. {vals.max():g})")
                any_issue = True
                continue
            pmin, pmax = bounds.get('min'), bounds.get('max')
            issues = []
            if pmin is not None:
                below = vals[vals < pmin]
                if len(below):
                    ex = [round(float(v), 2) for v in sorted(below.unique())[:5]]
                    issues.append(f"< {pmin}: {len(below)} value(s) "
                                  f"({100.0 * len(below) / len(vals):.2f}%), e.g. {ex}")
            if pmax is not None:
                above = vals[vals > pmax]
                if len(above):
                    ex = [round(float(v), 2) for v in sorted(above.unique(), reverse=True)[:5]]
                    issues.append(f"> {pmax}: {len(above)} value(s) "
                                  f"({100.0 * len(above) / len(vals):.2f}%), e.g. {ex}")
            if issues:
                any_issue = True
                print(f"    {col}")
                for i in issues:
                    print(f"      {i}")
                worst = max(
                    (len(vals[vals < pmin]) if pmin is not None else 0),
                    (len(vals[vals > pmax]) if pmax is not None else 0))
                if 100.0 * worst / len(vals) > 5:
                    print("      <<< PROBLEM: clipping more than 5% — the bound is "
                          "probably wrong, not the data")
        if not any_issue:
            print("    Every value is inside its configured bounds.")

    audit(df, dyn_cont, CFG.PLAUSIBLE_RANGES_DYNAMIC, "DYNAMIC CONTINUOUS")
    # Ordinal static predictors have no physiological range; A8 covers them.
    ordinal = set(CFG.ORDINAL_STATIC_FEATURES)
    audit(per_patient_static(df), [c for c in static_cont if c not in ordinal],
          CFG.PLAUSIBLE_RANGES_STATIC, "STATIC CONTINUOUS (per patient)")

    derived = [c for c in CFG.PLAUSIBLE_RANGES_STATIC if c in F37.V37_PRETX_STATIC]
    if derived:
        print(f"\n    (Ranges for {derived} apply to columns 02 derives; "
              f"not checkable on raw.)")


def a13_pretx(df):
    subsection("A13. Pre-transplant window")
    if 'obs_end_days' not in df.columns:
        print("    (skipped — no obs_end_days)")
        return
    pre = df[df['obs_end_days'] <= 0].drop_duplicates('patientkey')
    post = df[df['obs_end_days'] > 0]
    n_pat = df['patientkey'].nunique()
    print(f"    Patients with a pre-transplant row: {len(pre)}/{n_pat}")

    print(f"\n    PRETX_STATIC_SOURCES — coverage and pre-vs-post contrast:")
    for src, new in CFG.PRETX_STATIC_SOURCES.items():
        if src not in df.columns:
            print(f"      {src}: NOT IN DATA -> '{new}' would be all-NaN")
            continue
        cov = 100.0 * pre[src].notna().mean()
        print(f"      {src}")
        print(f"        -> {new}: {cov:.1f}% of patients have a value "
              f"(the rest get the train median)")
        print(f"        pre-Tx median {pre[src].median():.1f}  vs  "
              f"post-Tx median {post[src].median():.1f}")

    print(f"\n    PRETX_FFILL_BLOCK — pre-Tx coverage, and when the first real")
    print(f"    post-transplant measurement arrives (rows before it get the train mean):")
    for c in CFG.PRETX_FFILL_BLOCK:
        if c not in df.columns:
            print(f"      {c}: NOT IN DATA")
            continue
        cov = 100.0 * pre[c].notna().mean()
        first = post[post[c].notna()].groupby('patientkey')['time_step'].min()
        med = first.median() if len(first) else float('nan')
        p90 = first.quantile(0.9) if len(first) else float('nan')
        print(f"      {c[:56]:<56}")
        print(f"        pre-Tx coverage {cov:>5.1f}% | first post-Tx obs: "
              f"median t={med:g}, p90 t={p90:g}, {len(first)}/{n_pat} patients ever measured")

    other = [c for c in CFG.PRETX_FFILL_BLOCK if c not in CFG.PRETX_STATIC_SOURCES]
    if other:
        print(f"\n    Blocked but NOT lifted as a static: {other}")
        print(f"    That is deliberate when pre-Tx coverage is low or the feature is")
        print(f"    derivable from one that is lifted — confirm against the numbers above.")


def a14_nominal_levels(df):
    """Check that every observed code of a nominal predictor is in V37_NOMINAL_LEVELS."""
    subsection("A14. Codes of the nominal static predictors")
    problems = False
    for col, levels in F37.V37_NOMINAL_LEVELS.items():
        if col not in df.columns:
            print(f"    MISSING FROM DATA: {col}")
            problems = True
            continue
        observed = set(df[col].dropna().unique().tolist())
        unconfigured = sorted(v for v in observed if v not in set(levels))
        n_nan = int(df[col].isna().sum())
        if unconfigured:
            print(f"    {col}: codes {unconfigured} occur in data but are NOT in "
                  f"V37_NOMINAL_LEVELS")
            problems = True
        if n_nan:
            print(f"    {col}: {n_nan} NaN -> filled with {CFG.STATIC_MISSING_CODE}")
        never = sorted(v for v in levels if v not in observed)
        if never:
            print(f"    {col}: {len(never)} configured level(s) never occur: {never}")
    if not problems:
        print("    Every observed code is covered by V37_NOMINAL_LEVELS.")


def a15_config_crosscheck(df, flists):
    subsection("A15. Configured raw features vs actual columns")
    cols = set(df.columns)
    total_missing = []
    for k in ('static_cat', 'static_cont', 'dyn_bin', 'dyn_cont'):
        group = flists[k]
        miss = [c for c in group if c not in cols]
        total_missing += miss
        print(f"    {k:<12} {len(group):>3} configured, {len(group) - len(miss):>3} present")
        if miss:
            print(f"      MISSING FROM DATA: {miss}")

    meta_missing = [c for c in flists['meta'] if c not in cols]
    print(f"    {'meta':<12} {len(flists['meta']):>3} configured, "
          f"{len(flists['meta']) - len(meta_missing):>3} present")
    if meta_missing:
        print(f"      MISSING FROM DATA: {meta_missing}")
    total_missing += meta_missing

    configured = set(all_features(flists)) | set(flists['meta'])
    unused = [c for c in df.columns
              if not c.startswith('label_') and c not in configured]
    print(f"\n    Raw columns used by NO feature list ({len(unused)}):")
    for c in unused:
        uniq = df[c].dropna().unique()
        kind = "binary" if set(uniq.tolist()) <= {0, 1} else f"{len(uniq)} unique"
        print(f"      {c:<48} {kind}, NaN={int(df[c].isna().sum())}")

    print()
    if total_missing:
        print(f"    >>> 02_run_preprocess WILL FAIL: {len(total_missing)} configured "
              f"feature(s) absent from the parquet.")
    else:
        print("    >>> 02_run_preprocess will pass its fail-fast check.")


def main():
    section(f"STAGE A — RAW AUDIT AND DIAGNOSTICS ({CFG.FEATURES_VERSION})")
    print(f"  Base path: {CFG.BASE_PATH}")

    splits = load_raw_splits(CFG)
    if 'train' not in splits:
        print("  ERROR: no training data found.")
        return
    for name, d in splits.items():
        print(f"  {name:<11} {d.shape[0]:>7} rows x {d.shape[1]} cols")

    flists = F37.raw_feature_lists()
    drop = set(CFG.FEATURES_TO_DROP)
    for k in ('static_cat', 'static_cont', 'dyn_bin', 'dyn_cont'):
        flists[k] = [c for c in flists[k] if c not in drop]
    label = _label_col(flists)

    # Missing-value code replaced as in 02_run_preprocess.py
    df = splits['train'].replace(CFG.RAW_MISSING_SENTINEL, np.nan)

    a1_schema(splits)
    a2_label(splits, label)
    a3_time(splits)
    a3b_positive_rate_by_year(splits, label)
    a4_alignment(splits, label)
    a5_sentinels(splits)
    a6_static_cat(df, flists['static_cat'])
    a7_static_consistency(df, flists)
    a8_ordinals(df)
    a9_dyn_cont_ffill(df, flists['dyn_cont'])
    a10_outliers(df, flists['dyn_cont'], flists['static_cont'])
    a11_dyn_bin(df, flists['dyn_bin'])
    a12_plausibility(df, flists['dyn_cont'], flists['static_cont'])
    a13_pretx(df)
    a14_nominal_levels(df)
    a15_config_crosscheck(df, flists)

    section("NEXT STEP")
    print("""  Review the output above and update config/preprocess_config.py:
    FEATURES_TO_DROP              signal-free features only
    CATEGORICAL_USE_MISSING_CODE  driven by V37_STATIC_NOMINAL — check A5/A14
    ORDINAL_STATIC_FEATURES       driven by V37_STATIC_ORDINAL — check A8
    PLAUSIBLE_RANGES_*            check A12; anything clipping >5% is a bad bound
    LOG_TRANSFORM_FEATURES        check A10 for EXTREME flags
    STABILIZE_STATIC_FEATURES     check A7
    PRETX_FFILL_BLOCK /
    PRETX_STATIC_SOURCES          check A13
  and config/features_v37.py:
    V37_DYN_CONT_SPARSE           check A9 for high-NaN features without an 's'
    V37_NOMINAL_LEVELS            check A14 for unconfigured codes
    feature lists                 check A15 for unused raw columns

  Then run: 02_run_preprocess.py""")


if __name__ == '__main__':
    main()