"""Diagnostics of the preprocessed training set, used to select the predictors in 'selected'.

Checks, computed on the training set without the outcome:
  B1. Near-identical column pairs
  B2. Highly correlated continuous pairs
  B3. Highly correlated binary pairs
  B4. Constant and near-constant predictors
  B5. Medication categories that equal the union of their components
  B6. Number of levels of the static categorical predictors

The script prints a 'selected' block with one verdict per predictor and writes feature_evidence.csv.
"""

import os
import sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..')))
sys.path.insert(0, HERE)

from config import preprocess_config as CFG
from config.features_config import FEATURES_CONFIG
from _common import (resolve_features, section, subsection, cleaned_path,
                     per_patient_static, load_table)


# Checks

def b1_near_identical(df, dyn_cont):
    """Return (keep, drop, reason) for near-identical pairs."""
    subsection(f"B1. Near-Identical Pairs (>{CFG.DIAG_NEAR_IDENTICAL_PCT:.0f}% identical rows)")
    drops = []
    for i, a in enumerate(dyn_cont):
        for b in dyn_cont[i+1:]:
            if a not in df.columns or b not in df.columns: continue
            match_pct = (df[a] == df[b]).mean() * 100
            if match_pct > CFG.DIAG_NEAR_IDENTICAL_PCT:
                corr = df[a].corr(df[b])
                print(f"    {a}")
                print(f"      vs {b}   ({match_pct:.1f}% identical, r={corr:.4f})")
                drops.append((a, b, f"near-identical to {a} ({match_pct:.1f}%)"))
    if not drops:
        print("    None found.")
    return drops


def b2_corr_cont(df, dyn_cont, static_cont):
    """Return (keep, drop, reason) for correlated continuous pairs."""
    subsection(f"B2. Highly Correlated Continuous Pairs (|r| > {CFG.DIAG_CORR_DYN_CONT})")
    drops = []

    # Longitudinal
    present = [c for c in dyn_cont if c in df.columns]
    if len(present) > 1:
        cm = df[present].corr()
        pairs = []
        for i, a in enumerate(present):
            for j, b in enumerate(present):
                if j <= i: continue
                r = cm.loc[a, b]
                if abs(r) > CFG.DIAG_CORR_DYN_CONT:
                    pairs.append((a, b, r))
        pairs.sort(key=lambda x: abs(x[2]), reverse=True)
        for a, b, r in pairs:
            print(f"    |r|={abs(r):.4f}: {a}")
            print(f"               {b}")
            # Keep the predictor with the shorter name.
            keep, drop = (a, b) if len(a) <= len(b) else (b, a)
            drops.append((keep, drop, f"|r|={abs(r):.3f} with {keep}"))
        if not pairs:
            print("    (dynamic) None found.")

    # Static
    if len(static_cont) > 1:
        df_s = per_patient_static(df)
        stat_present = [c for c in static_cont if c in df_s.columns]
        cm = df_s[stat_present].corr()
        any_found = False
        for i, a in enumerate(stat_present):
            for j, b in enumerate(stat_present):
                if j <= i: continue
                r = cm.loc[a, b]
                if abs(r) > CFG.DIAG_CORR_DYN_CONT:
                    if not any_found:
                        print(f"\n    (static, |r| > {CFG.DIAG_CORR_DYN_CONT})")
                        any_found = True
                    print(f"    |r|={abs(r):.4f}: {a}  vs  {b}")
                    keep, drop = (a, b) if len(a) <= len(b) else (b, a)
                    drops.append((keep, drop, f"|r|={abs(r):.3f} with {keep}"))
    return drops


def b3_corr_bin(df, dyn_bin):
    """Return (keep, drop, reason) for correlated binary pairs."""
    subsection(f"B3. Highly Correlated Dynamic Binary (|r| > {CFG.DIAG_CORR_DYN_BIN})")
    drops = []
    present = [c for c in dyn_bin if c in df.columns]
    if len(present) > 1:
        cm = df[present].corr()
        pairs = []
        for i, a in enumerate(present):
            for j, b in enumerate(present):
                if j <= i: continue
                r = cm.loc[a, b]
                if abs(r) > CFG.DIAG_CORR_DYN_BIN:
                    pairs.append((a, b, r))
        pairs.sort(key=lambda x: abs(x[2]), reverse=True)
        for a, b, r in pairs:
            both = int(((df[a] == 1) & (df[b] == 1)).sum())
            a_only = int(((df[a] == 1) & (df[b] == 0)).sum())
            b_only = int(((df[a] == 0) & (df[b] == 1)).sum())
            print(f"    |r|={abs(r):.4f}: {a}  vs  {b}")
            print(f"      Both=1: {both} | A-only: {a_only} | B-only: {b_only}")
            # Keep the predictor with the higher positive rate.
            rate_a = df[a].mean(); rate_b = df[b].mean()
            keep, drop = (a, b) if rate_a >= rate_b else (b, a)
            drops.append((keep, drop, f"|r|={abs(r):.3f} with {keep}"))
        if not pairs:
            print("    None found.")
    return drops


def b4_low_variance(df, static_cat, static_cont, dyn_bin, dyn_cont):
    """Return (None, drop, reason) for constant and near-constant predictors."""
    subsection("B4. Low-Variance / Near-Constant Features")
    drops = []

    # Binary with a very low positive rate
    print(f"    Binary with positive rate < {CFG.DIAG_LOW_VAR_BIN_PCT}%:")
    any_found = False
    for c in dyn_bin:
        if c not in df.columns: continue
        rate = df[c].mean() * 100
        if rate < CFG.DIAG_LOW_VAR_BIN_PCT:
            print(f"      {c}: {rate:.2f}% positive")
            drops.append((None, c, f"low positive rate ({rate:.2f}%)"))
            any_found = True
    if not any_found: print("      None.")

    # Continuous with a very low coefficient of variation
    print(f"\n    Continuous with CV < {CFG.DIAG_LOW_VAR_CONT_CV}:")
    any_found = False
    for c in dyn_cont:
        if c not in df.columns: continue
        m, s = df[c].mean(), df[c].std()
        if m != 0:
            cv = abs(s / m)
            if cv < CFG.DIAG_LOW_VAR_CONT_CV:
                print(f"      {c}: CV={cv:.4f}")
                drops.append((None, c, f"low CV ({cv:.4f})"))
                any_found = True
    if not any_found: print("      None.")

    # Near-constant
    print(f"\n    Near-constant (>{CFG.DIAG_NEAR_CONSTANT_PCT}% one value):")
    any_found = False
    for c in static_cat + static_cont + dyn_bin + dyn_cont:
        if c not in df.columns: continue
        vc = df[c].value_counts(normalize=True)
        if len(vc) == 0: continue
        pct = vc.iloc[0] * 100
        if pct >= CFG.DIAG_NEAR_CONSTANT_PCT:
            print(f"      {c}: {pct:.2f}% = {vc.index[0]}")
            drops.append((None, c, f"near-constant ({pct:.2f}% = {vc.index[0]})"))
            any_found = True
    if not any_found: print("      None.")

    return drops


def b5_medcat(df):
    """Return (components, category, reason) for categories equal to their components."""
    subsection("B5. MedCat Parent/Child Redundancy")
    drops = []
    any_found = False
    for parent, children in CFG.MEDCAT_GROUPS.items():
        if parent not in df.columns: continue
        valid_children = [c for c in children if c in df.columns]
        if not valid_children: continue
        any_found = True

        parent_1 = df[parent] == 1
        any_child_1 = df[valid_children].max(axis=1) == 1
        parent_only = int((parent_1 & ~any_child_1).sum())
        child_only  = int((~parent_1 & any_child_1).sum())
        overlap     = int((parent_1 & any_child_1).sum())
        n_parent    = int(parent_1.sum())

        print(f"    {parent} (n_parent_1={n_parent})")
        print(f"      Children: {valid_children}")
        print(f"      Both=1: {overlap} | Parent-only: {parent_only} | Child-only: {child_only}")
        if n_parent > 0 and parent_only == 0 and child_only == 0:
            print(f"      → PERFECTLY REDUNDANT")
            drops.append((", ".join(valid_children), parent, "= OR of children"))
        elif n_parent > 0 and parent_only < n_parent * 0.05:
            print(f"      → MOSTLY REDUNDANT (parent adds <5% unique info)")
            drops.append((", ".join(valid_children), parent,
                          "mostly = OR of children (parent-only < 5%)"))
    if not any_found:
        print("    No MedCat parents found in data.")
    return drops


def b6_cat_cardinality(df, static_cat):
    subsection("B6. Static Categorical Effective Cardinality")
    df_s = per_patient_static(df)
    any_found = False
    for c in static_cat:
        if c not in df_s.columns: continue
        vc = df_s[c].value_counts(normalize=True)
        if len(vc) == 0: continue
        top_pct = vc.iloc[0] * 100
        if top_pct > 95:
            print(f"    {c}: {len(vc)} categories, top = {top_pct:.1f}%")
            any_found = True
    if not any_found:
        print("    No dominant (>95%) categories.")


# Suggested selection

# Verdicts in order of priority; the first that applies is used.

_SEVERITY = ['CONSTANT', 'NEAR-CONSTANT', 'DUPLICATE', 'RARE', 'REDUNDANT-PARENT', 'KEEP']


def resolve_evidence(flists, drops, cfg=None):
    """Return {feature: (verdict, evidence)} from the (keep, drop, reason) findings of B1-B5."""
    all_feats = (list(flists['static_cat']) + list(flists['static_cont']) +
                 list(flists['dyn_bin']) + list(flists['dyn_cont']))
    verdict = {f: ['KEEP', ''] for f in all_feats}

    # Pass 1: constant, near-constant and rare predictors (B4)
    for keep, drop, reason in drops:
        if keep is not None:
            continue
        if drop not in verdict:
            continue
        r = reason.lower()
        if 'near-constant' in r:
            code = 'CONSTANT' if '100.00%' in reason else 'NEAR-CONSTANT'
        elif 'low positive rate' in r:
            code = 'RARE'
        elif 'low cv' in r:
            code = 'NEAR-CONSTANT'
        else:
            continue
        if _SEVERITY.index(code) < _SEVERITY.index(verdict[drop][0]):
            verdict[drop] = [code, reason]

    # Pass 2: medication categories equal to their components (B5)
    for keep, drop, reason in drops:
        if keep is None or drop not in verdict:
            continue
        if keep in verdict:
            continue
        if verdict[drop][0] == 'KEEP':
            verdict[drop] = ['REDUNDANT-PARENT', reason]

    # Pass 3: pairs (B1-B3); one predictor of each pair is flagged
    condemned = {f for f, (c, _) in verdict.items() if c != 'KEEP'}
    seen_pairs = set()
    for keep, drop, reason in drops:
        if keep is None or drop not in verdict or keep not in verdict:
            continue
        pair = frozenset((keep, drop))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)

        # A predictor flagged earlier cannot cause another to be flagged.
        if keep in condemned and drop not in condemned:
            keep, drop = drop, keep
            reason = reason.replace(keep, drop)
        if keep in condemned and drop in condemned:
            continue
        if verdict[drop][0] != 'KEEP':
            continue

        verdict[drop] = ['DUPLICATE', reason]
        condemned.add(drop)
        if verdict[keep][0] == 'KEEP' and not verdict[keep][1]:
            verdict[keep][1] = f"retained over {drop}"

    return {f: tuple(v) for f, v in verdict.items()}


_SENTENCE = {
    'KEEP': 'keep',
    'RARE': 'rare but may still be informative — decide clinically',
    'DUPLICATE': 'duplicates a retained feature',
    'NEAR-CONSTANT': 'almost no variation in train',
    'CONSTANT': 'no variation in train — carries zero information',
    'REDUNDANT-PARENT': 'reconstructable from its retained children',
}


def print_selected_config_template(flists, evidence, out_dir='.'):
    """Print a 'selected' block with one verdict per predictor and write feature_evidence.csv."""
    print(f"\n{'=' * 70}\n  FEATURE INVENTORY — every feature listed, nothing removed\n{'=' * 70}")
    print("  Paste this over 'selected' in config/features_v37.py, then comment")
    print("  out whatever you decide to drop. The diagnostic supplies evidence;")
    print("  the clinical decision is yours.\n")
    print("  CONSTANT          no variation in train — safe to drop, zero information")
    print("  NEAR-CONSTANT     >99.5% one value — usually safe to drop")
    print("  DUPLICATE         near-identical to a feature kept above it")
    print("  REDUNDANT-PARENT  = OR of its children, which are kept")
    print("  RARE              low prevalence — NOT the same as uninformative;")
    print("                    for a 1.7% outcome a rare exposure can be the signal")
    print("  KEEP              nothing flagged\n")

    order = [('static_cat', 'static_cat'), ('static_cont', 'static_cont'),
             ('dyn_bin', 'dynamic_binary'), ('dyn_cont', 'dynamic_cont')]

    width = max((len(f) for f in evidence), default=40) + 4

    print("    'selected': {")
    print("        'name': 'selected',")
    print("        'need_calculation': False,")
    print("        'meta_cols': [")
    for c in flists['meta']:
        print(f"            '{c}',")
    print("        ],")

    counts = {}
    rows = []
    for key, label in order:
        print(f"        '{label}': [")
        for f in flists[key]:
            code, detail = evidence.get(f, ('KEEP', ''))
            counts[code] = counts.get(code, 0) + 1
            note = f"{_SENTENCE[code]} — {detail}" if code != 'KEEP' else (detail or 'keep')
            line = f"            '{f}',"
            tail = f"# {code}: {note}" if code != 'KEEP' else "# keep"
            print(f"{line:<{width + 14}}{tail}")
            rows.append({'feature': f, 'block': label, 'verdict': code,
                         'evidence': detail, 'note': note})
        print("        ],")
    print("    },")

    total = sum(counts.values())
    print(f"\n  {total} features. " +
          "  ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    n_safe = counts.get('CONSTANT', 0) + counts.get('NEAR-CONSTANT', 0)
    print(f"  {n_safe} carry (almost) no information and are safe to drop on statistics alone.")
    print(f"  {counts.get('DUPLICATE', 0)} duplicate a retained feature.")
    print(f"  {counts.get('RARE', 0)} are rare — review these clinically before dropping any.")

    path = os.path.join(out_dir, 'feature_evidence.csv')
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"\n  Wrote {path}")


# Main

def main():
    section(f"STAGE B DIAGNOSTICS — {CFG.FEATURES_VERSION} / {CFG.FULL_FEATURE_KEY}")

    train_path = cleaned_path(CFG, 'train')
    if not os.path.exists(train_path):
        print(f"  Cleaned output not found: {train_path}")
        print("  Run 02_run_preprocess.py first.")
        return

    df = load_table(train_path)
    print(f"  Cleaned train: {df.shape}")

    flists = resolve_features(CFG, FEATURES_CONFIG, CFG.FULL_FEATURE_KEY)

    drops = []

    drops += b1_near_identical(df, flists['dyn_cont'])
    drops += b2_corr_cont(df, flists['dyn_cont'], flists['static_cont'])
    drops += b3_corr_bin(df, flists['dyn_bin'])
    drops += b5_medcat(df)

    drops += b4_low_variance(df, flists['static_cat'], flists['static_cont'],
                             flists['dyn_bin'], flists['dyn_cont'])

    b6_cat_cardinality(df, flists['static_cat'])

    evidence = resolve_evidence(flists, drops)
    print_selected_config_template(flists, evidence, out_dir=CFG.OUTPUT_DIR)

    section("NEXT STEP")
    print("  1. Paste the 'selected' block above over the 'selected' entry")
    print("     in config/features_v37.py.")
    print("  2. Uncomment any features you want to KEEP (diagnostic is a suggestion,")
    print("     not a verdict — clinical reasoning trumps statistics).")
    print("  3. Run 04_run_validation.py.")


if __name__ == '__main__':
    main()