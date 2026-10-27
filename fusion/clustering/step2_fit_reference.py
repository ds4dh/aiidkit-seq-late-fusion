"""Step 2: fit the scaler of each embedding on the training set.

Dimensions with a training variance below DEAD_VAR_TOL are centred but not scaled and are excluded by live_mask.
The scaler and live_mask are applied unchanged to all splits.

Outputs in OUT_REF: reference_{embedding}.joblib and reference_dims_{embedding}.csv.
"""

import os

import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler

from exp_config import (OUT_HIDDEN, OUT_REF, EMB_DIMS)


# Settings
EMBEDDINGS = ['dyn_head']

SPLIT = 'train'  # fitted on the training set only

# Variance threshold for dimensions without variation
DEAD_VAR_TOL = 1e-8

def fit_one(embedding):
    """Fit and save the scaler and live_mask of one embedding."""
    emb_cols = [f'{embedding}_{i}' for i in range(EMB_DIMS[embedding])]
    path = os.path.join(OUT_HIDDEN, f'{SPLIT}_{embedding}.parquet')
    if not os.path.exists(path):
        print(f"  [skip] {embedding}: {path} not found")
        return

    df = pd.read_parquet(path)
    df = df[df['label'].isin([0, 1])].reset_index(drop=True)

    X = df[emb_cols].values.astype(np.float32)

    scaler = StandardScaler().fit(X)
    var = scaler.var_
    live_mask = var >= DEAD_VAR_TOL

    # Dimensions without variation are centred but not scaled.
    scaler.scale_ = np.where(live_mask, scaler.scale_, 1.0)

    n_live = int(live_mask.sum())
    n_dead = int((~live_mask).sum())
    print(f"\n  {embedding}: {X.shape[0]:,} patient-months x {X.shape[1]} dims")
    print(f"    live {n_live}/{X.shape[1]}, dead {n_dead} "
          f"(scale forced to 1.0, excluded by live_mask)")
    if n_dead:
        worst = float(var[~live_mask].max())
        print(f"    largest dead-dim variance: {worst:.2e}  "
              f"(would have been amplified {1 / max(np.sqrt(worst), 1e-30):.0f}x)")

    Z = scaler.transform(X)[:, live_mask]
    print(f"    max |z| on train after scaling: {np.abs(Z).max():.1f} "
          f"(>50 suggests a surviving near-dead dim — raise DEAD_VAR_TOL)")

    ref = {
        'scaler': scaler,
        'live_mask': live_mask,
        'emb_cols': emb_cols,
        'meta': {
            'embedding': embedding,
            'fit_split': SPLIT,
            'n_rows': int(X.shape[0]),
            'n_dims': int(X.shape[1]),
            'n_live': n_live,
            'dead_var_tol': DEAD_VAR_TOL,
        },
    }
    out = os.path.join(OUT_REF, f'reference_{embedding}.joblib')
    joblib.dump(ref, out)

    pd.DataFrame({
        'dim': np.arange(len(var)),
        'column': emb_cols,
        'train_var': var,
        'scale': scaler.scale_,
        'live': live_mask,
    }).to_csv(os.path.join(OUT_REF, f'reference_dims_{embedding}.csv'), index=False)

    print(f"    saved -> {out}")


def main():
    """Fit the scaler of every embedding."""
    print(f"Fitting frozen reference on '{SPLIT}' "
          f"({len(EMBEDDINGS)} embeddings, dead_var_tol={DEAD_VAR_TOL:g})")
    for embedding in EMBEDDINGS:
        fit_one(embedding)
    print("\nDone.")


if __name__ == '__main__':
    main()