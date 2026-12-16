"""Step 02: status of the 100 model predictors in the HCFMB data (appendix table 10)."""

import numpy as np
import pandas as pd

from ev_config import out_dir, STCS_CLEANED, FUSION_DIR
from crosswalk import CROSSWALK, BRAZIL_ONLY, selected_by_block, check_complete
from brazil_io import load_visits

OUT = out_dir('02_crosswalk')
ATTR = FUSION_DIR / 'outputs_final' / 'attribution' / 'nollr'


def importance():
    """Attribution and permutation importance of each predictor in Late-Gated."""
    ig = pd.concat([pd.read_csv(ATTR / 'baseline_attribution.csv').assign(pathway='baseline'),
                    pd.read_csv(ATTR / 'dynamic_attribution.csv').assign(pathway='longitudinal')])
    ig = ig[['feature', 'pathway', 'rank', 'mean_abs_ig']].rename(columns={'rank': 'ig_rank_in_pathway'})
    perm = pd.concat([pd.read_csv(ATTR / 'permutation_baseline.csv'),
                      pd.read_csv(ATTR / 'permutation_dynamic.csv')])
    perm = perm[['item', 'delta_auroc']].rename(columns={'item': 'feature', 'delta_auroc': 'perm_delta_auroc'})
    return ig.merge(perm, on='feature', how='left')


def brazil_coverage(v, sources: str):
    """% of transplants and of post-transplant visits with a source column filled."""
    cols = [c.strip() for c in sources.split(',') if c.strip() in v.columns]
    if not cols:
        return np.nan, np.nan
    post = v[v['obs_end_days'] > 0]
    filled_v = post[cols].notna().any(axis=1)
    filled_p = v.groupby('patientkey')[cols].apply(lambda d: d.notna().any().any())
    return round(100 * filled_p.mean(), 1), round(100 * filled_v.mean(), 1)


def main():
    check_complete()
    blocks = selected_by_block()
    train = pd.read_parquet(STCS_CLEANED['train'])
    v = load_visits()
    imp = importance()

    rows = []
    for block, feats in blocks.items():
        for f in feats:
            e = CROSSWALK[f]
            col = train[f]
            ref = (f'prev {col.mean():.3f}' if set(col.dropna().unique()) <= {0, 1}
                   else f'mean {col.mean():.2f} (sd {col.std():.2f})')
            cov_p, cov_v = brazil_coverage(v, e['brazil_source'])
            rows.append(dict(feature=f, block=block, status=e['status'], brazil_source=e['brazil_source'],
                             rule=e['rule'], note=e['note'], stcs_train_reference=ref,
                             brazil_pct_transplants_with_source=cov_p, brazil_pct_postTx_visits_with_source=cov_v))
    cw = pd.DataFrame(rows).merge(imp, on='feature', how='left')
    cw.to_csv(OUT / 'feature_crosswalk.csv', index=False)

    summ = pd.crosstab(cw['block'], cw['status'], margins=True, margins_name='total')
    summ.to_csv(OUT / 'status_summary.csv')

    top = cw.dropna(subset=['mean_abs_ig']).sort_values('mean_abs_ig', ascending=False).head(20)
    with open(OUT / 'report.md', 'w') as fh:
        fh.write('# Step 02 — feature crosswalk (100 model predictors)\n\n')
        fh.write('## Status by block\n\n' + summ.to_markdown() + '\n\n')
        fh.write('## The 20 predictors with the largest attribution in Late-Gated, and their HCFMB status\n\n')
        fh.write(top[['feature', 'pathway', 'mean_abs_ig', 'perm_delta_auroc', 'status']].to_markdown(index=False) + '\n\n')
        fh.write('## Absent predictors\n\n')
        fh.write(cw.loc[cw.status == 'absent', ['feature', 'block', 'stcs_train_reference', 'note']].to_markdown(index=False) + '\n\n')
        fh.write('## HCFMB columns without an STCS predictor\n\n' + ', '.join(BRAZIL_ONLY) + '\n')
    print((OUT / 'report.md').read_text())


if __name__ == '__main__':
    main()