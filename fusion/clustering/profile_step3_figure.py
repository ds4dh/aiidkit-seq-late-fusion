"""Profile step 3: Figure 6, drawn from the outputs of profile steps 1 and 2.

One row per month (1, 5 and 11):
  A: 2-D UMAP of the dyn_head embeddings, coloured by cluster, for display only.
     Infection cases among assigned patient-months are ringed.
  B: standardized mean difference of each predictor between each cluster and all other clusters.
     Rows are clusters ordered by infection rate; the five largest differences of each cluster are outlined.
"""
import os
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D

from exp_config import OUT_ROOT, ANCHOR_LABELS, OKABE_ITO
from attribution_plot_4_panel import DISPLAY_NAMES

warnings.filterwarnings('ignore', category=RuntimeWarning)

# Settings (as in profile steps 1 and 2)
EMBEDDING = 'dyn_head'
SPLIT = 'train'

ANCHORS_FIG = [1, 5, 11]
# Panel titles
ANCHOR_TITLES = {
    1: r'$\mathbf{X}_{\mathbf{1}}$ (Days 1-30)',
    5: r'$\mathbf{X}_{\mathbf{5}}$ (Days 121–150)',
    11: r'$\mathbf{X}_{\mathbf{11}}$ (Days 301–330)',
}

# Same number as in profile step 2
TOP_PER_CLUSTER = 5

VMAX_D = 1.5  # colour scale limit; larger values take the end colour
SHOW_INFECTION = True

# Predictor types shown in panel B: longitudinal, and baseline as descriptors
SIG_SOURCES = ('dyn_cont', 'dyn_bin', 'stat_cont', 'stat_cat')

# Baseline predictor that restates current age; excluded
DUP_STATIC_PREFIX = 'Patient Age at transplant (years)'

DROP_VARIABLES = ()
DROP_SUFFIXES = ('_dt',)  # time since last measurement

# Possible names of the silhouette column in the profile step 1 summary
SIL_CANDIDATES = ('silhouette_umap16', 'silhouette_16', 'silhouette',
                  'sil_umap16', 'silhouette_score', 'sil')

# Shorter labels used only in this figure (keys are DISPLAY_NAMES values)
FIG_ABBREV = {
    'Cardiovascular comorbidity': 'Cardiovascular comorb.',
    'Other medication (category)': 'Other medication',
    'Tx-related re-surgery': 'Tx re-surgery',
    'Total cholesterol': 'Total chol.',
    'HDL cholesterol': 'HDL chol.',
    'LDL cholesterol': 'LDL chol.',
    'Recent bacterial infection': 'Recent bacterial inf.',
    'Recent viral infection': 'Recent viral inf.',
    'Recent fungal infection': 'Recent fungal inf.',
    'Recent unknown infection': 'Recent unknown inf.',
}

# Layout in inches, measured from the top left
FIG_W = 5.2
MARGIN_X_MIN_IN = 0.14
PANEL_HDR_DX_IN = 0.26
PANEL_A_HDR = "Independent 2-D UMAP display"
PANEL_B_HDR = "Cluster signatures"
MARGIN_TOP_IN = 0.16
SUPTITLE_Y_IN = 0.05
PANEL_LET_Y_IN = 0.14
MARGIN_BOT_IN = 0.06

SCATTER_W_IN = 2.20
YLAB_IN = 0.88
ROW_TITLE_IN = 0.10
ROW_MIN_H_IN = 1.00
CELL_H_IN = 0.12
CELL_W_MAX_IN = 0.18
ROW_GAP_IN = 0.04
XLABEL_PAD_IN = 0.04
STRIP_H_IN = 0.34
CBAR_W_IN = 1.60
CBAR_H_IN = 0.08
TICK_FS = 5.9
XTICK_ROT = 45

# Paths
STEP_DIR = os.path.join(OUT_ROOT, 'cluster_profile')
STEP_TABLES = os.path.join(STEP_DIR, 'tables')
STEP_FIG = os.path.join(STEP_DIR, 'figures')
os.makedirs(STEP_FIG, exist_ok=True)

LABELS_PARQUET = os.path.join(STEP_TABLES, f'step1_cluster_labels_{EMBEDDING}_{SPLIT}.parquet')
PROFILE_CSV = os.path.join(STEP_TABLES, f'step1_cluster_profile_{EMBEDDING}_{SPLIT}.csv')
SUMMARY_CSV = os.path.join(STEP_TABLES, f'step1_anchor_summary_{EMBEDDING}_{SPLIT}.csv')
SIG_CSV = os.path.join(STEP_TABLES, f'step2_cluster_signatures_{EMBEDDING}_{SPLIT}.csv')

# Style
# colour index = infection-rate rank within the month (0 = highest)
VIVID = [OKABE_ITO['vermillion'], OKABE_ITO['orange'], OKABE_ITO['blue'],
         OKABE_ITO['sky_blue'], OKABE_ITO['green'], OKABE_ITO['purple'],
         OKABE_ITO['black']]
NOISE_C = '#DCDCDC'
POOL_C = '#9A9A9A'
DIVERGE = LinearSegmentedColormap.from_list(
    'blue_white_orange', [OKABE_ITO['blue'], '#FFFFFF', OKABE_ITO['orange']])
_GREEN = OKABE_ITO.get('bluish_green', OKABE_ITO.get('green', '#009E73'))
# black: longitudinal continuous, green: longitudinal binary, blue: baseline
SRC_COLOR = {'dyn_cont': '#1B1B1B', 'dyn_bin': _GREEN,
             'stat_cont': '#0072B2', 'stat_cat': '#0072B2'}

RC = {
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 7.0, 'axes.titlesize': 7.0, 'axes.labelsize': 7.0,
    'xtick.labelsize': TICK_FS, 'ytick.labelsize': TICK_FS, 'legend.fontsize': 6.0,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
    'figure.facecolor': 'white', 'savefig.facecolor': 'white',
    'pdf.fonttype': 42, 'ps.fonttype': 42,  # editable text in the PDF
    'savefig.dpi': 600,
    'svg.fonttype': 'none',  # editable text in the SVG
}

# Labels
_PREFIX = ('Med_', 'Lab_', 'Idx_', 'Vital_', 'Vir_', 'Inf_', 'OrgEv_',
           'Rej_', 'Comorb_', 'Immu_', 'MedCat_', 'OrganLab_')
_SUFFIX = ('_Last30d_mean', '_Last30d_max', '_Last30d', '_Last', '_Current')
_unmapped = set()


def clean_label(f):
    """Return the display label: DISPLAY_NAMES, then FIG_ABBREV, then a fallback that is reported."""
    raw = str(f)
    name = DISPLAY_NAMES.get(raw)
    if name is None:
        _unmapped.add(raw)
        s = raw
        for p in _PREFIX:
            if s.startswith(p):
                s = s[len(p):]
                break
        for q in _SUFFIX:
            if s.endswith(q):
                s = s[:-len(q)]
                break
        name = s.replace('_monitored', ' monitored').replace('_', ' ').strip()
    return FIG_ABBREV.get(name, name)


def label_for(a):
    """Return the panel title of a month."""
    return ANCHOR_TITLES.get(a, ANCHOR_LABELS.get(a, f"M{a}"))


def as_bool(s):
    """Convert a column to booleans."""
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin(['true', '1'])


def resolve_sil_column(summ):
    """Return the name of the silhouette column in the profile step 1 summary."""
    for c in SIL_CANDIDATES:
        if c in summ.columns:
            return c
    loose = [c for c in summ.columns if 'sil' in c.lower()]
    if len(loose) == 1:
        print(f"NOTE: silhouette column resolved loosely as '{loose[0]}'")
        return loose[0]
    raise SystemExit(
        "anchor summary has no recognizable silhouette column.\n"
        f"  tried: {list(SIL_CANDIDATES)}\n"
        f"  loose matches: {loose}\n"
        f"  available: {list(summ.columns)}\n"
        "Add the correct name to SIL_CANDIDATES.")


def reduce_features(sig):
    """Remove restated, time-since-last-measurement and missing-level predictors, then duplicate levels.

    Missing levels are removed before duplicate levels, so a two-level variable keeps its non-missing level.
    """
    n_in = len(sig)
    sig = sig[sig['source'].isin(SIG_SOURCES)]
    sig = sig[~sig['feature'].str.startswith(DUP_STATIC_PREFIX)]
    sig = sig[~sig['variable'].isin(DROP_VARIABLES)]
    sig = sig[~sig['feature'].str.endswith(DROP_SUFFIXES)]
    sig = sig[~((sig['source'] == 'stat_cat')
                & sig['feature'].str.contains('=Missing'))]

    keep = []
    n_collapsed = 0
    for (_a, _v), g in sig.groupby(['anchor', 'variable']):
        levels = sorted(g['feature'].unique())
        if len(levels) == 2:
            w = g.pivot_table(index='cluster', columns='feature', values='d')
            if np.allclose(w[levels[0]].values, -w[levels[1]].values, atol=1e-9):
                levels = levels[:1]
                n_collapsed += 1
        keep.append(g[g['feature'].isin(levels)])
    sig = pd.concat(keep, ignore_index=True)
    print(f"  reductions: {n_in} -> {len(sig)} rows "
          f"({n_collapsed} complementary level pair(s) collapsed)")
    return sig


def label_band_in(labels, fs=TICK_FS, pad=XLABEL_PAD_IN, rot=XTICK_ROT):
    """Return the height in inches needed for the rotated tick labels."""
    longest = max((len(s) for s in labels), default=0)
    return longest * 0.52 * fs / 72.0 * np.sin(np.radians(rot)) + pad


def place(x_in, y_in, w_in, h_in, fig_h):
    """Add axes at a position given in inches from the top left of the figure."""
    return [x_in / FIG_W, 1.0 - (y_in + h_in) / fig_h, w_in / FIG_W, h_in / fig_h]


def top_features(s_c):
    """Return the top predictors by |d| of one cluster, one level per variable, ties broken by name."""
    return list(s_c.dropna(subset=['abs_d'])
                   .sort_values(['abs_d', 'feature'], ascending=[False, True])
                   .drop_duplicates('variable')
                   .head(TOP_PER_CLUSTER)['feature'])


# Panel A
def draw_scatter(ax, lab_a, order, color_of, sil):
    """Draw panel A for one month."""
    xy = lab_a[['display_x', 'display_y']].values
    cl = lab_a['cluster'].values

    m = cl == -1
    ax.scatter(xy[m, 0], xy[m, 1], s=1.9, c=NOISE_C, marker='.',
               alpha=0.65, linewidths=0, zorder=1, rasterized=True)

    pooled = [c for c in order if c not in color_of]
    if pooled:
        m = np.isin(cl, pooled)
        ax.scatter(xy[m, 0], xy[m, 1], s=2.8, c=POOL_C, marker='.',
                   alpha=0.75, linewidths=0, zorder=2, rasterized=True)

    for c in order:
        if c not in color_of:
            continue
        m = cl == c
        ax.scatter(xy[m, 0], xy[m, 1], s=3.2, c=color_of[c], marker='o',
                   alpha=0.75, linewidths=0, zorder=3, rasterized=True)

    if SHOW_INFECTION and 'label' in lab_a.columns:
        # Infection cases are ringed among assigned patient-months only.
        m = (lab_a['label'].values == 1) & (cl >= 0)
        ax.scatter(xy[m, 0], xy[m, 1], s=7.0, facecolors='none',
                   edgecolors='#000000', linewidths=0.35, marker='o',
                   alpha=0.85, zorder=4, rasterized=True)

    for c in order:
        if c not in color_of:
            continue
        m = cl == c
        ax.text(np.median(xy[m, 0]), np.median(xy[m, 1]), f"{c}",
                fontsize=5.8, fontweight='bold', ha='center', va='center',
                zorder=6,
                bbox=dict(boxstyle='round,pad=0.14', fc='white',
                          ec=color_of[c], lw=0.6, alpha=0.92))

    x0, x1 = xy[:, 0].min(), xy[:, 0].max()
    y0, y1 = xy[:, 1].min(), xy[:, 1].max()
    ax.set_xlim(x0 - 0.04 * (x1 - x0), x1 + 0.04 * (x1 - x0))
    ax.set_ylim(y0 - 0.18 * (y1 - y0), y1 + 0.04 * (y1 - y0))

    if np.isfinite(sil):
        ax.text(0.03, 0.03, f"silhouette = {sil:.2f}",
                transform=ax.transAxes, fontsize=5.8, va='bottom', ha='left',
                color='#333333',
                bbox=dict(boxstyle='round,pad=0.2', fc='#F7F7F7',
                          ec='#CFCFCF', lw=0.45))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor('#CCCCCC')


# Panel B
def draw_heatmap(ax, sig_a, order, cols, src_of, topsets, ylabels, ycolors):
    """Draw panel B for one month."""
    dmap = sig_a.set_index(['cluster', 'feature'])['d'].to_dict()

    M = np.full((len(order), len(cols)), np.nan)
    for i, c in enumerate(order):
        for j, f in enumerate(cols):
            M[i, j] = dmap.get((c, f), np.nan)

    cmap = DIVERGE.copy()
    cmap.set_bad('#E4E4E4')
    im = ax.imshow(M, cmap=cmap, vmin=-VMAX_D, vmax=VMAX_D, aspect='auto')

    for i, c in enumerate(order):
        own = topsets[c]
        for j, f in enumerate(cols):
            if f in own:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                       edgecolor='#000000', lw=0.8, zorder=5))

    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([clean_label(f) for f in cols], rotation=XTICK_ROT,
                       ha='right', rotation_mode='anchor', fontsize=TICK_FS)
    for tick, f in zip(ax.get_xticklabels(), cols):
        tick.set_color(SRC_COLOR.get(src_of.get(f), '#1B1B1B'))

    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(ylabels, fontsize=TICK_FS)
    for tick, col in zip(ax.get_yticklabels(), ycolors):
        tick.set_color(col)
        tick.set_fontweight('bold')

    ax.set_xticks(np.arange(-.5, len(cols), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(order), 1), minor=True)
    ax.grid(which='minor', color='white', lw=0.45)
    ax.tick_params(which='minor', length=0)
    ax.tick_params(which='major', length=1.5, pad=1.5)
    for s in ax.spines.values():
        s.set_edgecolor('#BFBFBF')
        s.set_linewidth(0.4)
    ax.tick_params(which='major', length=1.5, pad=1.5, color='#BFBFBF')
    return im, int(np.isnan(M).sum())


def main():
    """Draw and save Figure 6."""
    plt.rcParams.update(RC)
    for p in (LABELS_PARQUET, PROFILE_CSV, SUMMARY_CSV, SIG_CSV):
        if not os.path.exists(p):
            raise SystemExit(f"missing input: {p}")

    labels_all = pd.read_parquet(LABELS_PARQUET)
    if 'display_x' not in labels_all.columns:
        raise SystemExit("labels parquet has no display_x/display_y — "
                         "re-run step 1 with SAVE_DISPLAY_2D = True")

    prof = pd.read_csv(PROFILE_CSV)
    summ = pd.read_csv(SUMMARY_CSV)
    sig = pd.read_csv(SIG_CSV)

    sil_col = resolve_sil_column(summ)

    # Predictors shown
    n0 = len(sig)
    sig = sig[as_bool(sig['rankable'])]
    print(f"signatures: {n0} rows -> {len(sig)} rankable")
    sig = reduce_features(sig)
    print(f"  retained for the figure: {len(sig)} rows")

    anchors = [a for a in ANCHORS_FIG if (labels_all['anchor'] == a).any()]
    if not anchors:
        raise SystemExit(f"no anchors from {ANCHORS_FIG} present in the labels parquet")
    skipped = [a for a in sorted(labels_all['anchor'].unique()) if a not in anchors]
    if skipped:
        print(f"anchors drawn: {[label_for(a) for a in anchors]}  "
              f"(not drawn, still in the tables: {[label_for(a) for a in skipped]})")

    src_of = sig.drop_duplicates('feature').set_index('feature')['source'].to_dict()
    src_order = {'dyn_cont': 0, 'dyn_bin': 1, 'stat_cont': 2, 'stat_cat': 3}

    # Per month: clusters ordered by infection rate
    per_anchor = {}
    for a in anchors:
        prof_a = (prof[(prof['anchor'] == a) & ~as_bool(prof['is_noise'])]
                  .sort_values('rate_ratio_vs_anchor', ascending=False))
        order = [int(c) for c in prof_a['cluster']]
        color_of = {c: VIVID[j] for j, c in enumerate(order[:len(VIVID)])}
        if len(order) > len(VIVID):
            print(f"  NOTE: {label_for(a)} has k={len(order)} > {len(VIVID)} palette "
                  f"colours; the lowest-risk clusters are pooled grey in the scatter")

        sig_a = sig[sig['anchor'] == a]
        tops = {c: top_features(sig_a[sig_a['cluster'] == c]) for c in order}

        maxabs = sig_a.groupby('feature')['abs_d'].max()
        cols = sorted(set().union(*[set(v) for v in tops.values()]),
                      key=lambda f: (src_order.get(src_of.get(f), 9),
                                     -float(maxabs.get(f, 0.0)), f))

        ylabels, ycolors = [], []
        for c in order:
            r = prof_a[prof_a['cluster'] == c].iloc[0]
            ylabels.append(f"c{c} · n={int(r['n'])} · "
                           f"{100 * float(r['inf_rate']):.1f}%")
            ycolors.append(color_of.get(c, POOL_C))

        per_anchor[a] = dict(order=order, color_of=color_of, sig_a=sig_a,
                             tops=tops, cols=cols,
                             ylabels=ylabels, ycolors=ycolors,
                             band=label_band_in([clean_label(f) for f in cols]))
        print(f"  {label_for(a)}: {len(order)} clusters x {len(cols)} features "
              f"(label band {per_anchor[a]['band']:.2f} in)")

    # Layout
    ks = [len(per_anchor[a]['order']) for a in anchors]
    heat_h = [k * CELL_H_IN for k in ks]
    unit_h = [heat_h[i] + per_anchor[a]['band'] for i, a in enumerate(anchors)]
    scat_h = [ROW_MIN_H_IN] * len(anchors)

    max_cols = max(len(per_anchor[a]['cols']) for a in anchors)
    avail = FIG_W - 2 * MARGIN_X_MIN_IN - SCATTER_W_IN - YLAB_IN
    cell_w = min(CELL_W_MAX_IN, avail / max_cols)
    heat_region = max_cols * cell_w

    content_w = SCATTER_W_IN + YLAB_IN + heat_region
    margin_l = (FIG_W - content_w) / 2.0
    heat_x0 = margin_l + SCATTER_W_IN + YLAB_IN

    block_h = [max(scat_h[i], unit_h[i]) for i in range(len(anchors))]

    fig_h = (MARGIN_TOP_IN
             + sum(ROW_TITLE_IN + block_h[i] for i in range(len(anchors)))
             + (len(anchors) - 1) * ROW_GAP_IN
             + STRIP_H_IN + MARGIN_BOT_IN)

    fig = plt.figure(figsize=(FIG_W, fig_h))

    y = MARGIN_TOP_IN
    im = None
    n_grey = 0
    for i, a in enumerate(anchors):
        pa = per_anchor[a]
        k = ks[i]
        y += ROW_TITLE_IN

        lab_a = labels_all[labels_all['anchor'] == a].reset_index(drop=True)
        srow = summ[summ['anchor'] == a]
        sil = float(srow[sil_col].iloc[0]) if len(srow) else np.nan

        ax_l = fig.add_axes(place(margin_l, y + (block_h[i] - scat_h[i]) / 2.0,
                                  SCATTER_W_IN, scat_h[i], fig_h))
        draw_scatter(ax_l, lab_a, pa['order'], pa['color_of'], sil)

        hw = len(pa['cols']) * cell_w
        hx = heat_x0 + (heat_region - hw) / 2.0
        hy = y + (block_h[i] - unit_h[i]) / 2.0
        ax_r = fig.add_axes(place(hx, hy, hw, heat_h[i], fig_h))
        im, ng = draw_heatmap(ax_r, pa['sig_a'], pa['order'], pa['cols'],
                              src_of, pa['tops'], pa['ylabels'], pa['ycolors'])
        n_grey += ng

        n = len(lab_a)
        noise_pct = 100.0 * float((lab_a['cluster'].values == -1).mean())
        ax_l.set_title(f"{label_for(a)} · n={n} · k={k} · noise {noise_pct:.0f}%",
                       fontsize=6.2, fontweight='bold', pad=3, loc='center')

        y += block_h[i] + (ROW_GAP_IN if i < len(anchors) - 1 else 0.0)

    # Panel letters
    ylet = 1.0 - PANEL_LET_Y_IN / fig_h
    for x_in, letter, hdr in ((margin_l, "A", PANEL_A_HDR),
                              (margin_l + SCATTER_W_IN, "B", PANEL_B_HDR)):
        fig.text(x_in / FIG_W, ylet, letter, fontsize=9, fontweight='bold',
                 va='baseline', ha='left')
        fig.text((x_in + PANEL_HDR_DX_IN) / FIG_W, ylet, hdr, fontsize=6.8,
                 fontweight='bold', va='baseline', ha='left')

    # Legend and colour bar
    ax_s = fig.add_axes(place(margin_l, y, content_w, STRIP_H_IN, fig_h))
    ax_s.axis('off')

    handles = [Patch(facecolor=NOISE_C, edgecolor='none', label='noise (unassigned)')]
    if SHOW_INFECTION and 'label' in labels_all.columns:
        handles.append(Line2D([], [], marker='o', linestyle='none',
                              markerfacecolor='none', markeredgecolor='black',
                              markersize=3.2, label='infection case'))
    if any(k > len(VIVID) for k in ks):
        handles.append(Patch(facecolor=POOL_C, edgecolor='none',
                             label='lower-risk clusters (pooled)'))
    ax_s.legend(handles=handles, loc='upper left', ncol=1, frameon=False,
                fontsize=5.9, handlelength=1.1, borderpad=0.15,
                labelspacing=0.30, bbox_to_anchor=(0.0, 1.02))

    # colour bar under panel B
    cb_x = heat_x0 + heat_region / 2.0 - CBAR_W_IN / 2.0
    cax = fig.add_axes(place(cb_x, y + 0.05, CBAR_W_IN, CBAR_H_IN, fig_h))
    cb = fig.colorbar(im, cax=cax, orientation='horizontal', extend='both')
    cb.set_label("standardized mean difference", fontsize=5.8, labelpad=2)
    cb.ax.tick_params(labelsize=5.8, length=1.5, pad=1)
    cb.outline.set_linewidth(0.5)

    tag = "_".join(f"M{a}" for a in anchors)
    png = os.path.join(STEP_FIG, f'step3_main_{EMBEDDING}_{SPLIT}_{tag}.png')
    svg = os.path.join(STEP_FIG, f'step3_main_{EMBEDDING}_{SPLIT}_{tag}.svg')
    fig.savefig(png, dpi=600)
    fig.savefig(svg, dpi=600)
    plt.close(fig)

    if n_grey:
        print(f"WARNING: {n_grey} grey cells — with per-anchor columns every "
              f"feature should be rankable for every cluster at its anchor; "
              f"check step 2's feature x anchor eligibility")
    if _unmapped:
        print(f"WARNING: {len(_unmapped)} features not in DISPLAY_NAMES, labelled "
              f"by heuristic: {sorted(_unmapped)}")
    print(f"saved ({FIG_W:.2f} x {fig_h:.2f} in, cell {cell_w:.3f} x "
          f"{CELL_H_IN:.3f} in, silhouette from '{sil_col}'):\n  {png}\n  {svg}")


if __name__ == '__main__':
    main()