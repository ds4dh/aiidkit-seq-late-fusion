"""Step 3: HDBSCAN parameter grid, selection of the setting, and agreement on the test set.

The dyn_head embeddings of the training patient-months at months 1, 5 and 11 are standardized,
projected to 16 dimensions with UMAP and clustered with HDBSCAN for every setting of the grid
and five UMAP seeds.
A setting is retained if, at every month, it gives three to six clusters and at most half of the
patient-months unassigned, and if the adjusted Rand index across UMAP seeds is at least 0.60.
Retained settings are ranked by min_samples, then by the lowest ARI, then by the unassigned fraction.
The selected setting is applied to the test set.

The silhouette coefficient (projected space) and DBCV (standardized space) are reported, not used for selection.
"""
import os
import time
import shutil
import warnings
import itertools

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import hdbscan
from sklearn.metrics import adjusted_rand_score

from exp_config import (OUT_FIG, OUT_TABLES, TIME_STEP, OKABE_ITO)
from cluster_utils import (load_embedding, project, run_hdbscan, evaluate,
                           view_2d, mlabel)

warnings.filterwarnings(
    'ignore',
    message=r'n_jobs value .* overridden to 1 by setting random_state',
    category=UserWarning,
)

# Data and projection
EMBEDDING  = 'dyn_head'
SPLIT      = 'train'
TEST_SPLIT = 'test'  # None to skip the test-set agreement

PROJECTION = 'umap'
PROJ_DIM   = 16

# Parameter grid
MCS_GRID         = [20, 30, 40, 50, 60, 90, 120, 150]
MIN_SAMPLES_GRID = [5, 7, 10, 12, 15, 20, 25, 30, 35, 40]

# Fixed HDBSCAN settings
EPS    = 0.0
METHOD = 'eom'

SEEDS = [42, 123, 7, 2024, 99]
SEED  = SEEDS[0]  # seed shown in the panels

ANCHORS_SWEEP = [1, 5, 11]  # months 1, 5 and 11
MIN_N         = 20

# Run options
RUN_SWEEP        = True  # False: rank an existing CSV
SKIP_TRIVIAL_FIG = True  # no figure if every month has fewer than 2 clusters
FIG_DPI          = 120
MAKE_HEATMAPS    = True

# Selection rules, fixed before inspecting the clusters
RUN_RANK = True

K_MIN, K_MAX = 3, 6  # number of clusters at every month
NOISE_CEIL   = 0.50  # maximum unassigned fraction
ARI_FLOOR    = 0.60

# Retained settings are sorted by min_samples (ascending), lowest ARI (descending)
# and mean unassigned fraction (ascending).
SORT_KEYS = ['min_samples', 'ari_min', 'noise_mean']
SORT_ASC  = [True, False, True]

TOP_N         = 20
COPY_TOP_FIGS = 10  # number of top figures copied to _top/
RUN_HELDOUT   = True  # apply the selected setting to TEST_SPLIT

RUN_TAG = f"{EMBEDDING}_{SPLIT}_featured_{PROJECTION}_dim{PROJ_DIM}"
OUT_DIR = os.path.join(OUT_FIG, 'sweep_hdbscan', RUN_TAG)
CSV_PATH = os.path.join(OUT_TABLES, f'sweep_{RUN_TAG}.csv')
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(OUT_TABLES, exist_ok=True)

PAL = [OKABE_ITO['blue'], OKABE_ITO['vermillion'], OKABE_ITO['green'],
       OKABE_ITO['orange'], OKABE_ITO['purple'], OKABE_ITO['sky_blue'],
       OKABE_ITO['yellow']]

CONFIG_KEYS = ['min_cluster_size', 'min_samples', 'eps', 'method']


# Parameter grid

def combo_tag(mcs, ms):
    """Return the file tag of a setting."""
    return f"mcs{int(mcs):03d}_ms{int(ms):03d}_eps{EPS:.2f}".replace('.', 'p') + f"_{METHOD}"


def prepare_anchors():
    """Return, per month, the standardized embeddings, one UMAP projection per seed and a 2-D view."""
    df_all, Z_all, live_cols = load_embedding(EMBEDDING, SPLIT)
    print(f"  {EMBEDDING}/{SPLIT}: {len(df_all)} rows, {len(live_cols)} live dims")

    anchors = [a for a in ANCHORS_SWEEP if (df_all[TIME_STEP] == a).sum() >= MIN_N]
    if not anchors:
        raise SystemExit(f"No requested anchor has >= {MIN_N} rows.")

    out = []
    for anchor in anchors:
        t0 = time.time()
        sel = (df_all[TIME_STEP] == anchor).values
        sub = df_all[sel]
        Xstd = Z_all[sel].astype(np.float64)
        out.append({
            'anchor': anchor, 'label': mlabel(anchor), 'n': len(sub),
            'n_pos': int((sub['label'].values == 1).sum()),
            'Xstd': Xstd,
            # one projection per seed, reused for every setting
            'Xproj': {s: project(Xstd, PROJECTION, PROJ_DIM, s) for s in SEEDS},
            'v2d': view_2d(Xstd, SEED),
            'inf': sub['label'].values == 1,
            'cache': {},
        })
        print(f"  prepared {mlabel(anchor)}: n={len(sub)} "
              f"pos={out[-1]['n_pos']} ({time.time() - t0:.1f}s)")
    return out


def evaluate_cached(anchor, labels):
    """Return evaluate() for a label vector, cached because many settings give the same labels."""
    key = labels.tobytes()
    hit = anchor['cache'].get(key)
    if hit is None:
        hit = evaluate(anchor['Xproj'][SEED], anchor['Xstd'], labels)
        anchor['cache'][key] = hit
    return hit


def median_pairwise_ari(labs):
    """Return the median pairwise ARI across seeds, over points assigned in both runs."""
    aris = []
    for i in range(len(labs)):
        for j in range(i + 1, len(labs)):
            both = (labs[i] >= 0) & (labs[j] >= 0)
            if both.sum() >= 20:
                aris.append(adjusted_rand_score(labs[i][both], labs[j][both]))
    return float(np.median(aris)) if aris else np.nan


def draw_panel(ax, anchor, labels, sil, dbcv, n_clusters, noise_frac, ari):
    """Draw the clusters of one month in the 2-D view."""
    v2d, inf = anchor['v2d'], anchor['inf']
    for k in sorted(set(labels.tolist())):
        m = labels == k
        if k == -1:
            ax.scatter(v2d[m & ~inf, 0], v2d[m & ~inf, 1], s=10, c='lightgrey',
                       marker='o', edgecolors='none')
            ax.scatter(v2d[m & inf, 0], v2d[m & inf, 1], s=48, c='lightgrey',
                       marker='X', edgecolors='black', linewidths=0.5)
        else:
            c = PAL[k % len(PAL)]
            ax.scatter(v2d[m & ~inf, 0], v2d[m & ~inf, 1], s=14, c=c,
                       marker='o', edgecolors='none', alpha=0.75)
            ax.scatter(v2d[m & inf, 0], v2d[m & inf, 1], s=48, c=c,
                       marker='X', edgecolors='black', linewidths=0.5)

    f = lambda v: f"{v:.2f}" if np.isfinite(v) else "—"
    ax.set_title(f"{anchor['label']} (day {30 * anchor['anchor']}, n={anchor['n']})\n"
                 f"k={n_clusters}  noise={noise_frac:.0%}  ARI={f(ari)}\n"
                 f"sil={f(sil)}  DBCV={f(dbcv)}", fontsize=8.5)
    ax.set_xticks([]); ax.set_yticks([])


def run_combo(anchors, mcs, ms):
    """Cluster every month with one setting and return the result rows and the figure."""
    ncols = min(4, len(anchors))
    nrows = int(np.ceil(len(anchors) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.8 * ncols, 3.8 * nrows),
                             constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()

    rows = []
    for ax, anchor in zip(axes, anchors):
        labs = [run_hdbscan(anchor['Xproj'][s], mcs, ms, EPS, METHOD) for s in SEEDS]
        ari = median_pairwise_ari(labs)
        n_collapsed = int(sum(1 for c in labs if c.max() < 1))

        # metrics and panel of the display seed
        sil, dbcv, n_clusters, noise_frac = evaluate_cached(anchor, labs[0])
        ks = [int(c.max() + 1) if c.max() >= 0 else 0 for c in labs]
        noises = [float((c == -1).mean()) for c in labs]

        draw_panel(ax, anchor, labs[0], sil, dbcv, n_clusters, noise_frac, ari)
        rows.append({'min_cluster_size': mcs, 'min_samples': ms,
                     'eps': EPS, 'method': METHOD,
                     'month': anchor['label'], 'day': anchor['anchor'],
                     'n': anchor['n'], 'n_pos': anchor['n_pos'],
                     'n_clusters': n_clusters,
                     'k_median_seeds': float(np.median(ks)),
                     'noise_frac': noise_frac,
                     'noise_median_seeds': float(np.median(noises)),
                     'silhouette': sil, 'dbcv': dbcv,
                     'ari': ari, 'n_collapsed_seeds': n_collapsed})
    for ax in axes[len(anchors):]:
        ax.axis('off')

    dim_txt = '' if PROJECTION == 'none' else f'(dim={PROJ_DIM})'
    cfg = (f"{EMBEDDING} | {SPLIT} | proj={PROJECTION}{dim_txt} | "
           f"mcs={mcs} ms={ms} eps={EPS} {METHOD}")
    fig.suptitle(f"HDBSCAN across anchors — {cfg}\n"
                 f"o = no infection   X = infection   ARI = median cross-seed "
                 f"({len(SEEDS)} seeds)   sil in proj space, DBCV in frozen space",
                 fontsize=11)
    return rows, fig


def heatmaps(df):
    """Save heatmaps of the metrics over the parameter grid."""
    hm_dir = os.path.join(OUT_DIR, '_summary')
    os.makedirs(hm_dir, exist_ok=True)

    metrics = [('ari', 'cross-seed ARI', 'viridis'),
               ('dbcv', 'DBCV (frozen space)', 'viridis'),
               ('silhouette', 'silhouette (projected space)', 'viridis'),
               ('n_clusters', 'number of clusters', 'magma'),
               ('noise_frac', 'noise fraction', 'cividis')]

    saved = []
    for metric, nice, cmap in metrics:
        piv = (df.groupby(['min_cluster_size', 'min_samples'])[metric]
                 .mean().unstack()
                 .reindex(index=MCS_GRID, columns=MIN_SAMPLES_GRID))
        if not np.isfinite(piv.values).any():
            continue

        fig, ax = plt.subplots(figsize=(5.0, 4.2), constrained_layout=True)
        im = ax.imshow(piv.values, aspect='auto', cmap=cmap, origin='lower')
        ax.set_xticks(range(len(MIN_SAMPLES_GRID)))
        ax.set_xticklabels(MIN_SAMPLES_GRID, fontsize=7, rotation=90)
        ax.set_yticks(range(len(MCS_GRID)))
        ax.set_yticklabels(MCS_GRID, fontsize=7)
        ax.set_xlabel('min_samples', fontsize=8)
        ax.set_ylabel('min_cluster_size', fontsize=8)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                if np.isfinite(v):
                    txt = f"{v:.0f}" if metric == 'n_clusters' else f"{v:.2f}"
                    ax.text(j, i, txt, ha='center', va='center',
                            fontsize=5.5, color='white')
        fig.colorbar(im, ax=ax, shrink=0.8)
        fig.suptitle(f"{nice} — mean across anchors\n"
                     f"{EMBEDDING} | {SPLIT} | proj={PROJECTION}(dim={PROJ_DIM})"
                     f"   (blank = undefined, < 2 clusters)", fontsize=10)
        p = os.path.join(hm_dir, f'heatmap_{metric}.png')
        fig.savefig(p, dpi=130)
        plt.close(fig)
        saved.append(p)
    return saved


def merge_and_save(old, new_rows):
    """Merge new rows with an existing results table and save it."""
    new = pd.DataFrame(new_rows)
    df = pd.concat([old, new], ignore_index=True) if len(old) else new
    if df.empty:
        return df
    df = df.drop_duplicates(subset=CONFIG_KEYS + ['month'], keep='last')
    df = df.sort_values(CONFIG_KEYS + ['day']).reset_index(drop=True)
    df.to_csv(CSV_PATH, index=False)
    return df


def sweep():
    """Run the parameter grid and return the results table."""
    combos = list(itertools.product(MCS_GRID, MIN_SAMPLES_GRID))
    print(f"Sweep: {len(combos)} combos x {len(SEEDS)} seeds "
          f"({len(MCS_GRID)} mcs x {len(MIN_SAMPLES_GRID)} ms, "
          f"eps={EPS}, method={METHOD})")
    print(f"Output folder: {OUT_DIR}")

    print("\nPreparing anchors (projection per seed + 2-D canvas, computed once)…")
    anchors = prepare_anchors()

    old = pd.read_csv(CSV_PATH) if os.path.exists(CSV_PATH) else pd.DataFrame()

    all_rows, t_start = [], time.time()
    for i, (mcs, ms) in enumerate(combos, 1):
        tag = combo_tag(mcs, ms)
        rows, fig = run_combo(anchors, mcs, ms)
        if SKIP_TRIVIAL_FIG and all(r['n_clusters'] < 2 for r in rows):
            plt.close(fig)
        else:
            fig.savefig(os.path.join(OUT_DIR, f'{tag}.png'), dpi=FIG_DPI)
            plt.close(fig)
        all_rows.extend(rows)

        if i % 10 == 0 or i == len(combos):
            el = time.time() - t_start
            eta = (el / i) * (len(combos) - i) / 60
            print(f"  [{i}/{len(combos)}] {tag}  "
                  f"({el / 60:.1f} min elapsed, ~{eta:.1f} min left)")
            merge_and_save(old, all_rows)

    df = merge_and_save(old, all_rows)
    print(f"\nSweep done: {len(combos)} combos, {len(df)} rows in {CSV_PATH}")

    if MAKE_HEATMAPS:
        print("\nBuilding summary heatmaps…")
        for p in heatmaps(df):
            print(f"  {p}")
    return df


# Selection

def rank(df):
    """Apply the selection rules and return the ranked settings and all settings."""
    need = df['month'].nunique()

    agg = df.groupby(CONFIG_KEYS).agg(
        n_months=('month', 'nunique'),
        k_min=('n_clusters', 'min'),
        k_max=('n_clusters', 'max'),
        ari_mean=('ari', 'mean'),
        ari_min=('ari', 'min'),  # lowest across months
        sil_mean=('silhouette', 'mean'),
        noise_mean=('noise_frac', 'mean'),
        noise_max=('noise_frac', 'max'),
        dbcv_mean=('dbcv', 'mean'),
        dbcv_min=('dbcv', 'min'),
        collapsed_max=('n_collapsed_seeds', 'max'),
    ).reset_index()

    agg['passed'] = ((agg['n_months'] >= need)
                     & (agg['k_min'] >= K_MIN) & (agg['k_max'] <= K_MAX)
                     & (agg['noise_max'] <= NOISE_CEIL)
                     & agg['ari_min'].notna())
    kept = agg[agg['passed']].copy()

    print(f"{len(agg)} configs, {need} anchors "
          f"({', '.join(sorted(df['month'].unique()))})")
    print(f"gate: {K_MIN} <= k <= {K_MAX} at every anchor, "
          f"noise <= {NOISE_CEIL:.0%}, present in >= {need} anchors")
    print(f"  -> {len(kept)} passed, {len(agg) - len(kept)} rejected")
    if kept.empty:
        raise SystemExit("Nothing passed. Widen K_MIN/K_MAX or raise NOISE_CEIL.")

    n_before = len(kept)
    kept = kept[kept['ari_min'] >= ARI_FLOOR].copy()
    print(f"  -> {len(kept)} of {n_before} also meet ari_min >= {ARI_FLOOR}")
    if kept.empty:
        raise SystemExit(f"No config reaches ari_min >= {ARI_FLOOR}.")

    kept = kept.sort_values(SORT_KEYS, ascending=SORT_ASC).reset_index(drop=True)
    kept.insert(0, 'rank', np.arange(1, len(kept) + 1))
    return kept, agg


def copy_top_figs(kept, n):
    """Copy the figures of the top n settings to _top/."""
    if not n:
        return []
    top_dir = os.path.join(OUT_DIR, '_top')
    shutil.rmtree(top_dir, ignore_errors=True)
    os.makedirs(top_dir, exist_ok=True)
    copied = []
    for r in kept.head(n).itertuples(index=False):
        tag = combo_tag(r.min_cluster_size, r.min_samples)
        src = os.path.join(OUT_DIR, f'{tag}.png')
        if os.path.exists(src):
            dst = os.path.join(top_dir, f'rank{r.rank:02d}_{tag}.png')
            shutil.copyfile(src, dst)
            copied.append(dst)
    return copied


def do_rank(df):
    """Rank the settings, print and save the result."""
    kept, agg = rank(df)

    show = ['rank', 'min_cluster_size', 'min_samples',
            'k_min', 'k_max', 'ari_min', 'ari_mean', 'noise_mean', 'noise_max',
            'sil_mean', 'dbcv_min', 'dbcv_mean', 'collapsed_max']
    print(f"\nTop {min(TOP_N, len(kept))} of {len(kept)} ")
    print(kept[show].head(TOP_N).to_string(
        index=False, float_format=lambda v: f"{v:.3f}"))

    if (kept['dbcv_mean'] < 0).all():
        print("\n[!] Every ranked config has negative mean DBCV. These are "
              "reproducible\n    stratifications of a continuous representation, "
              "not density-separated\n    clusters. Word the manuscript accordingly.")
    if (kept['collapsed_max'] > 0).any():
        n_c = int((kept['collapsed_max'] > 0).sum())
        print(f"[!] {n_c} ranked config(s) collapsed to < 2 clusters under at "
              f"least one seed;\n    check collapsed_max before adopting one.")

    ranked_path = os.path.join(OUT_TABLES, f'sweep_{RUN_TAG}_ranked.csv')
    all_path = os.path.join(OUT_TABLES, f'sweep_{RUN_TAG}_allconfigs.csv')
    kept.to_csv(ranked_path, index=False)
    agg.to_csv(all_path, index=False)

    copied = copy_top_figs(kept, COPY_TOP_FIGS)
    print(f"\nSaved:\n  {ranked_path}\n  {all_path}")
    if copied:
        print(f"  {os.path.dirname(copied[0])}  ({len(copied)} top figures)")
    return kept


# Test-set agreement

def heldout(kept):
    """Apply the selected setting to the test set.

    Test patient-months are projected with the UMAP fitted on the training set and assigned to clusters.
    The ARI compares these assignments with a clustering refitted on the projected test data.
    """
    if not TEST_SPLIT:
        return
    r = kept.iloc[0]
    mcs, ms = int(r.min_cluster_size), int(r.min_samples)
    print(f"\n{'═' * 78}\nHeld-out concordance on '{TEST_SPLIT}' "
          f"— rank-1 config mcs={mcs} ms={ms} eps={EPS} {METHOD}")

    tr_df, tr_Z, _ = load_embedding(EMBEDDING, SPLIT)
    te_df, te_Z, _ = load_embedding(EMBEDDING, TEST_SPLIT)

    import umap
    rows = []
    for a in ANCHORS_SWEEP:
        Xtr = tr_Z[(tr_df[TIME_STEP] == a).values].astype(np.float64)
        Xte = te_Z[(te_df[TIME_STEP] == a).values].astype(np.float64)
        if len(Xte) < 60:
            print(f"  {mlabel(a)}: test n={len(Xte)} too small, skipped")
            continue

        mapper = umap.UMAP(n_components=PROJ_DIM, n_neighbors=min(30, len(Xtr) - 1),
                           min_dist=0.0, random_state=SEED).fit(Xtr)
        cl = hdbscan.HDBSCAN(min_cluster_size=mcs, min_samples=ms,
                             cluster_selection_epsilon=EPS,
                             cluster_selection_method=METHOD,
                             metric='euclidean', prediction_data=True)
        cl.fit(mapper.embedding_)
        Zte = mapper.transform(Xte)
        te_pred, _ = hdbscan.approximate_predict(cl, Zte)
        assign_rate = float((te_pred >= 0).mean())

        # Refit with parameters scaled to the smaller test set
        mcs_te = max(2 * K_MIN, int(round(mcs / len(Xtr) * len(Xte))))
        ms_te = max(3, int(round(ms * mcs_te / max(mcs, 1))))
        te_refit = run_hdbscan(Zte, mcs_te, ms_te, EPS, METHOD)
        k_refit = int(te_refit.max() + 1) if te_refit.max() >= 0 else 0

        both = (te_pred >= 0) & (te_refit >= 0)
        xsplit = (adjusted_rand_score(te_pred[both], te_refit[both])
                  if both.sum() >= 20 else np.nan)

        print(f"  {mlabel(a):>5}: assign={assign_rate:.2f}  "
              f"xsplitARI={xsplit:.2f}  refit mcs/ms={mcs_te}/{ms_te}  "
              f"k_refit={k_refit}  (train n={len(Xtr)}, test n={len(Xte)})")
        rows.append(dict(anchor=a, label=mlabel(a),
                         min_cluster_size=mcs, min_samples=ms, eps=EPS,
                         method=METHOD, train_n=len(Xtr), test_n=len(Xte),
                         refit_mcs=mcs_te, refit_ms=ms_te, refit_k=k_refit,
                         assign_rate=round(assign_rate, 3),
                         cross_split_ari=round(float(xsplit), 3)
                         if np.isfinite(xsplit) else np.nan))

    p = os.path.join(OUT_TABLES, f'heldout_{RUN_TAG}.csv')
    pd.DataFrame(rows).to_csv(p, index=False)
    print(f"  saved {p}")


def main():
    """Run the grid, the selection and the test-set agreement."""
    if RUN_SWEEP:
        df = sweep()
    else:
        if not os.path.exists(CSV_PATH):
            raise SystemExit(f"RUN_SWEEP=False but no CSV at {CSV_PATH}")
        df = pd.read_csv(CSV_PATH)
        print(f"Ranking existing table: {CSV_PATH} ({len(df)} rows)")

    if RUN_RANK:
        print("\n" + "═" * 78)
        kept = do_rank(df)
        if RUN_HELDOUT:
            heldout(kept)


if __name__ == '__main__':
    main()