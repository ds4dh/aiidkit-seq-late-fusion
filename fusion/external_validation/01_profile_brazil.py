"""Step 01: description of the HCFMB export (cohort, visits, infection agents, label rates, baseline)."""

import numpy as np
import pandas as pd

from ev_config import (out_dir, STCS_RAW, STCS_CLEANED, TARGET_COL, WINDOW_DAYS,
                       MAX_FOLLOWUP_DAYS, MIN_FOLLOWUP_DAYS, STCS_REF)
from brazil_io import load_visits, load_agent_types, add_agent_flags, window_index, eligible

OUT = out_dir('01_profile')
PERIODS = [(0, 1, 'month 1'), (2, 6, 'months 2-6'), (7, 12, 'months 7-12'),
           (13, 24, 'year 2'), (25, 120, 'years 3-10')]  # by predicted month n + 1


# Cohort structure

def cohort_summary(v: pd.DataFrame) -> pd.DataFrame:
    first = v.groupby('patientkey').first()
    fu = v.groupby('patientkey')['obs_end_days'].max()
    post = v[v['obs_end_days'] > 0].copy()
    post['gap'] = post.groupby('patientkey')['obs_end_days'].diff()
    win = post.assign(w=window_index(post['obs_end_days'])).groupby('patientkey')['w'].nunique()
    n_windows = (np.minimum(fu, MAX_FOLLOWUP_DAYS) // WINDOW_DAYS + 1)

    rows = [
        ('transplants (patientkey)', v['patientkey'].nunique()),
        ('distinct persons', v['person_id'].nunique()),
        ('persons with >1 transplant in export', int((first.groupby('person_id').size() > 1).sum())),
        ('kidney-pancreas transplants', int((first['organ'] == 'Pancreas-Rim').sum())),
        ('transplanted at another center', int((first['transplant_performed_externally'] == 1).sum())),
        ('visits (rows, incl. day-0 row)', len(v)),
        ('visits per transplant, median', float(v.groupby('patientkey').size().median())),
        ('days between post-tx visits, median', float(post['gap'].median())),
        ('days between post-tx visits, IQR', f"{post['gap'].quantile(.25):.0f}-{post['gap'].quantile(.75):.0f}"),
        ('follow-up days (last visit), median', float(fu.median())),
        ('follow-up days, IQR', f'{fu.quantile(.25):.0f}-{fu.quantile(.75):.0f}'),
        ('follow-up beyond 3600 days (cap, 120 windows)', int((fu > MAX_FOLLOWUP_DAYS).sum())),
        (f'follow-up <= {MIN_FOLLOWUP_DAYS} days (exclusion rule)', int((fu <= MIN_FOLLOWUP_DAYS).sum())),
        ('patient-months on STCS grid (capped)', int(n_windows.sum())),
        ('share of 30-day windows with >=1 visit (post-tx)', round(float(win.sum() / (n_windows - 1).clip(lower=1).sum()), 3)),
        ('age at transplant < 18', int((first['patient_age_at_transplant_years'] < 18).sum())),
    ]
    elig = eligible(v)
    rows += [
        ('ELIGIBLE under STCS rules (adult, kidney-only, >30 d follow-up, first transplant per person)', int(elig.sum())),
        ('eligible: patient-months on STCS grid (capped)', int(n_windows[elig[elig].index].sum())),
    ]
    return pd.DataFrame(rows, columns=['item', 'value'])


def column_profile(v: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in v.columns:
        if c in ('agents',):
            continue
        s = v[c]
        varies = v.groupby('patientkey')[c].nunique(dropna=True)
        rows.append(dict(column=c, dtype=str(s.dtype), pct_missing=round(100 * s.isna().mean(), 1),
                         n_levels=s.nunique(), pct_patients_varying=round(100 * (varies > 1).mean(), 1),
                         top_values=' | '.join(map(str, s.dropna().value_counts().index[:6]))[:120]))
    return pd.DataFrame(rows)


# Infections and candidate labels

def agents_table(v: pd.DataFrame, types: dict) -> pd.DataFrame:
    ex = v[['patientkey', 'agents']].explode('agents').dropna()
    t = ex.groupby('agents').agg(visits=('patientkey', 'size'), patients=('patientkey', 'nunique')).reset_index()
    t['type'] = t['agents'].map(types)
    return t.rename(columns={'agents': 'agent'}).sort_values(['type', 'visits'], ascending=[True, False])


def bacterial_episodes(v: pd.DataFrame, types: dict, gap_days: int = 30) -> pd.DataFrame:
    """One row per transplant, bacterial agent and visit; an episode starts when the same agent was
    not recorded in the previous gap_days days."""
    ex = v[['patientkey', 'obs_end_days', 'agents']].explode('agents').dropna()
    ex = ex[ex['agents'].map(types) == 'Bacteria'].sort_values(['patientkey', 'agents', 'obs_end_days'])
    ex['prev'] = ex.groupby(['patientkey', 'agents'])['obs_end_days'].shift()
    ex['new_episode'] = (ex['prev'].isna() | ((ex['obs_end_days'] - ex['prev']) > gap_days)).astype(int)
    return ex


def repeats_table(ep: pd.DataFrame) -> pd.DataFrame:
    g = ep.groupby('agents').agg(records=('new_episode', 'size'), episodes=('new_episode', 'sum'))
    g['records_per_episode'] = (g['records'] / g['episodes']).round(2)
    return g.sort_values('records', ascending=False).reset_index().rename(columns={'agents': 'agent'})


def brazil_patient_months(v: pd.DataFrame, ep: pd.DataFrame) -> pd.DataFrame:
    """Patient-months n = 0..N of each transplant with two labels for month n + 1.

    label_any: a bacterial agent is recorded at a visit in month n + 1
    label_new: a new bacterial episode (agent not recorded in the previous 30 days) starts in month n + 1
    Follow-up ends at the last visit; month n is labelled only if month n + 1 ends by the last visit.
    """
    fu = v.groupby('patientkey')['obs_end_days'].max().clip(upper=MAX_FOLLOWUP_DAYS)
    ep = ep.assign(w=window_index(ep['obs_end_days']))
    any_w = ep.groupby(['patientkey', 'w']).size().rename('any')
    new_w = ep[ep['new_episode'] == 1].groupby(['patientkey', 'w']).size().rename('new')
    rows = []
    for pk, last in fu.items():
        n_max = int(last // WINDOW_DAYS) - 1           # month n + 1 must end by the last visit
        for n in range(0, n_max + 1):
            rows.append((pk, n))
    pm = pd.DataFrame(rows, columns=['patientkey', 'n'])
    key = list(zip(pm['patientkey'], pm['n'] + 1))
    pm['label_any'] = [int(k in any_w.index) for k in key]
    pm['label_new'] = [int(k in new_w.index) for k in key]
    return pm


def stcs_patient_months() -> pd.DataFrame:
    frames = []
    for s, p in STCS_CLEANED.items():
        d = pd.read_parquet(p, columns=['patientkey', 'time_step', TARGET_COL])
        frames.append(d[d[TARGET_COL].isin([0, 1])].assign(split=s))
    return pd.concat(frames).rename(columns={'time_step': 'n'})


def period_rates(pm: pd.DataFrame, label: str) -> list:
    out = [('all', len(pm), pm[label].sum(), pm[label].mean())]
    for lo, hi, name in PERIODS:
        sub = pm[(pm['n'] + 1 >= lo) & (pm['n'] + 1 <= hi)]
        out.append((name, len(sub), sub[label].sum(), sub[label].mean() if len(sub) else np.nan))
    return out


def label_rates(pm_br: pd.DataFrame, pm_st: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for src, pm, lab in [('STCS (all splits)', pm_st, TARGET_COL),
                         ('HCFMB label_any', pm_br, 'label_any'),
                         ('HCFMB label_new', pm_br, 'label_new')]:
        for period, n, ev, r in period_rates(pm, lab):
            rows.append(dict(source=src, period=period, patient_months=n, events=int(ev), rate_pct=round(100 * r, 2)))
    return pd.DataFrame(rows)


# Baseline comparison on shared variables

def _med(s):
    s = s.dropna()
    return f'{s.median():.1f} [{s.quantile(.25):.1f}-{s.quantile(.75):.1f}] (n={len(s)})'


def _pct(mask, denom):
    return f'{int(mask.sum())} ({100 * mask.sum() / denom:.1f}%)'


def baseline_comparison(v: pd.DataFrame, pm_br: pd.DataFrame) -> pd.DataFrame:
    st = pd.concat([pd.read_parquet(p) for p in STCS_RAW.values()])
    keep = pd.concat([pd.read_parquet(p, columns=['patientkey']) for p in STCS_CLEANED.values()])['patientkey'].unique()
    st = st[st['patientkey'].isin(keep)]                      # analytic cohort
    st = st.sort_values(['patientkey', 'time_step'])
    st_any = st.groupby('patientkey')[TARGET_COL].apply(lambda s: (s == 1).any())
    st_fu = st.groupby('patientkey')['obs_end_days'].max()
    s1 = st.groupby('patientkey').first()
    b1 = v.groupby('patientkey').first()
    b_fu = v.groupby('patientkey')['obs_end_days'].max()
    b_any = pm_br.groupby('patientkey')['label_new'].max()
    nS, nB = len(s1), len(b1)
    cit_b = b1['cold_ischemia_time_hours_component'] + b1['cold_ischemia_time_minutes_component'].fillna(0) / 60
    living_b = b1['donor_type'].eq('Vivo')

    rows = [
        ('Transplants, n', nS, nB),
        ('Age at transplant, years', _med(s1['Patient Age at transplant (years)']), _med(b1['patient_age_at_transplant_years'])),
        ('Female', _pct(s1['Patient Sex'] == 0, nS), _pct(b1['patient_sex'] == 'F', nB)),
        ('Living donor', _pct(s1['Donor Type'].isin([2, 3]), nS), _pct(living_b, nB)),
        ('DCD donor', _pct(s1['Donor Type'] == 1, nS), '0 (not coded)'),
        ('Donor age, years (deceased donors)', _med(s1.loc[s1['Donor Type'].isin([0, 1]), 'Donor Age at transplant (years)']),
         _med(b1.loc[~living_b, 'deceased_donor_age_years'])),
        ('Cold ischemia, hours (deceased donors)', _med(s1.loc[s1['Donor Type'].isin([0, 1]), 'Cold ischemia time (hours)']),
         _med(cit_b[~living_b])),
        ('Re-transplant', _pct(s1['Re-transplant'] == 1, nS), _pct(b1['re_transplant'] == 1, nB)),
        ('Peritoneal dialysis pre-Tx', _pct(s1['Dialysis Type (Pre-Tx)'] == 1, nS), _pct(b1['dialysis_access_pre_tx'] == 'CATETER_TENCKHOFF', nB)),
        ('Ethnicity: Caucasian / BRANCA', _pct(s1['Patient Ethnicity'] == 2, nS), _pct(b1['patient_ethnicity'] == 'BRANCA', nB)),
        ('Ethnicity: African / NEGRA', _pct(s1['Patient Ethnicity'] == 0, nS), _pct(b1['patient_ethnicity'] == 'NEGRA', nB)),
        ('Ethnicity: PARDA (no STCS level)', '-', _pct(b1['patient_ethnicity'] == 'PARDA', nB)),
        ('Follow-up, days', _med(st_fu), _med(b_fu)),
        ('Any bacterial infection label during follow-up', _pct(st_any, nS),
         f"{_pct(b_any.reindex(b1.index).fillna(0) == 1, nB)} (label_new)"),
    ]
    return pd.DataFrame(rows, columns=['variable', 'STCS', 'HCFMB'])



def main():
    types = load_agent_types()
    v = add_agent_flags(load_visits(), types)

    cs = cohort_summary(v)
    cp = column_profile(v)
    at = agents_table(v, types)

    # Eligible transplants only
    elig = eligible(v)
    ve = v[v['patientkey'].isin(elig[elig].index)]
    ep = bacterial_episodes(ve, types)
    rp = repeats_table(ep)
    pm_br = brazil_patient_months(ve, ep)
    pm_st = stcs_patient_months()
    lr = label_rates(pm_br, pm_st)
    bc = baseline_comparison(ve, pm_br)

    for name, df in [('cohort_summary', cs), ('column_profile', cp), ('agents_by_type', at),
                     ('bacterial_repeats', rp), ('label_rates', lr), ('baseline_comparison', bc)]:
        df.to_csv(OUT / f'{name}.csv', index=False)
    pm_br.to_csv(OUT / 'brazil_candidate_labels.csv', index=False)

    type_counts = at.groupby('type')[['visits']].sum()
    with open(OUT / 'report.md', 'w') as f:
        f.write('# Step 01 — HCFMB export profile\n\n')
        f.write('## Cohort structure\n\n' + cs.to_markdown(index=False) + '\n\n')
        f.write('Sections below the agent table use ELIGIBLE transplants only. '
                'STCS columns use the analytic cohort files (cleaned splits) for labels and the raw splits for baseline.\n\n')
        f.write('## Infection agents by type (visit records, all transplants)\n\n' + type_counts.to_markdown() + '\n\n')
        f.write('## Bacterial agents: records per episode (episode = same agent not seen in prior 30 days)\n\n'
                + rp.head(15).to_markdown(index=False) + '\n\n')
        f.write('## 30-day label rate per patient-month\n\n' + lr.to_markdown(index=False) + '\n\n')
        f.write('## Baseline comparison\n\n' + bc.to_markdown(index=False) + '\n')

    print((OUT / 'report.md').read_text())


if __name__ == '__main__':
    main()