"""Shared functions of the clustering scripts.

Embeddings are standardized with the scaler fitted on the training set (step2_fit_reference.py),
and dimensions without variance in the training set are removed.
The silhouette coefficient is computed in the projected space and DBCV in the standardized space.
"""

import os

import numpy as np
import pandas as pd
import joblib
import hdbscan
from hdbscan.validity import validity_index
from sklearn.metrics import silhouette_score

from exp_config import OUT_HIDDEN, OUT_REF, ANCHOR_LABELS, TIME_STEP, EMB_DIMS


def mlabel(anchor):
    """Return the month label, e.g. 'M5'."""
    return ANCHOR_LABELS.get(anchor, f"M{anchor}")


def load_embedding(embedding, split):
    """Return (df, Z, live_cols), with Z standardized by the training scaler and restricted to live dimensions.

    Dimensions without variance in the training set would dominate Euclidean distances after scaling.
    """
    emb_cols = [f'{embedding}_{i}' for i in range(EMB_DIMS[embedding])]
    df = pd.read_parquet(os.path.join(OUT_HIDDEN, f'{split}_{embedding}.parquet'))
    df = df[df['label'].isin([0, 1])].reset_index(drop=True)

    ref = joblib.load(os.path.join(OUT_REF, f'reference_{embedding}.joblib'))
    Z = ref['scaler'].transform(df[emb_cols].values.astype(np.float32))[:, ref['live_mask']]
    live_cols = [c for c, keep in zip(emb_cols, ref['live_mask']) if keep]
    return df, Z, live_cols


def project(Xstd, proj, dim, seed):
    """Project the standardized embeddings of one month with UMAP before clustering."""
    if proj == 'umap':
        import umap
        nn = min(30, Xstd.shape[0] - 1)
        d = min(dim, Xstd.shape[0] - 1)
        return umap.UMAP(n_components=d, n_neighbors=nn, min_dist=0.0,
                         random_state=seed).fit_transform(Xstd)
    raise ValueError(f"unknown projection {proj!r}")


def run_hdbscan(Xproj, mcs, ms, eps=0.0, method='eom'):
    """Return HDBSCAN labels; -1 marks unassigned points."""
    clu = hdbscan.HDBSCAN(min_cluster_size=int(mcs),
                          min_samples=int(ms) if ms else None,
                          cluster_selection_epsilon=float(eps),
                          cluster_selection_method=method,
                          metric='euclidean')
    return clu.fit_predict(Xproj.astype(np.float64))


def evaluate(Xproj, Xstd, labels):
    """Return (silhouette, DBCV, number of clusters, unassigned fraction).

    The silhouette coefficient is computed in the projected space and DBCV in the standardized space.
    """
    mask = labels != -1
    n_clusters = len(set(labels[mask].tolist()))
    noise_frac = float((labels == -1).mean())
    sil = dbcv = np.nan
    if n_clusters >= 2 and mask.sum() > n_clusters:
        try:
            sil = float(silhouette_score(Xproj[mask], labels[mask]))
        except Exception:
            pass
        try:
            dbcv = float(validity_index(Xstd.astype(np.float64), labels))
        except Exception:
            pass
    return sil, dbcv, n_clusters, noise_frac


def view_2d(Xstd, seed):
    """Return a 2-D UMAP used only for display, independent of the HDBSCAN parameters."""
    import umap
    nn = min(30, Xstd.shape[0] - 1)
    return umap.UMAP(n_components=2, n_neighbors=nn, min_dist=0.1,
                     random_state=seed).fit_transform(Xstd)