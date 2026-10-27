"""Random search of tree-based model hyperparameters on the validation set.

For each model, the settings of exp_trees.py and 30 random settings are compared by validation AUROC.
"""
import json, itertools, random
import pandas as pd
import xgboost as xgb, lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from fusion_config import TRAIN_CSV, VAL_CSV, TARGET_COL, STATIC_FEATURES, DYNAMIC_FEATURES
from data import load_flat

SEED, N_CONFIGS = 42, 30
OUT = 'outputs_final/paper_explorations/tree_hparam_search.csv'
random.seed(SEED)

df_tr, scaler, _, _ = load_flat(TRAIN_CSV)
df_val, _, _, _ = load_flat(VAL_CSV, scaler=scaler)
feats = [f for f in STATIC_FEATURES + DYNAMIC_FEATURES if f in df_tr.columns]
Xtr, ytr = df_tr[feats].values, df_tr[TARGET_COL].values
Xva, yva = df_val[feats].values, df_val[TARGET_COL].values

GRIDS = {
    'XGBoost':  dict(max_depth=[3, 4, 5, 6, 8], learning_rate=[0.02, 0.05, 0.1],
                     subsample=[0.7, 0.8, 1.0], colsample_bytree=[0.6, 0.8, 1.0],
                     min_child_weight=[1, 5, 20], reg_lambda=[1, 5, 20]),
    'LightGBM': dict(max_depth=[3, 4, 5, 6, -1], learning_rate=[0.02, 0.05, 0.1],
                     subsample=[0.7, 0.8, 1.0], colsample_bytree=[0.6, 0.8, 1.0],
                     min_child_samples=[20, 50, 200], num_leaves=[15, 31, 63]),
    'RandomForest': dict(n_estimators=[300, 500], max_depth=[6, 10, 15, 20, None],
                         min_samples_leaf=[1, 5, 20, 50], max_features=['sqrt', 0.3, 0.5]),
}
# Settings of exp_trees.py, evaluated first
CURRENT = {
    'XGBoost':  dict(max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                     min_child_weight=1, reg_lambda=1),
    'LightGBM': dict(max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                     min_child_samples=20, num_leaves=31),
    'RandomForest': dict(n_estimators=300, max_depth=10, min_samples_leaf=1, max_features='sqrt'),
}

def fit_eval(name, p):
    """Fit one model and return its validation AUROC."""
    if name == 'XGBoost':
        m = xgb.XGBClassifier(n_estimators=1000, eval_metric='auc', early_stopping_rounds=20,
                              tree_method='hist', verbosity=0, random_state=SEED, **p)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    elif name == 'LightGBM':
        m = lgb.LGBMClassifier(n_estimators=1000, subsample_freq=1, metric='auc',
                               random_state=SEED, verbose=-1, **p)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)],
              callbacks=[lgb.early_stopping(20, verbose=False)])
    else:
        m = RandomForestClassifier(n_jobs=-1, random_state=SEED, **p)
        m.fit(Xtr, ytr)
    return roc_auc_score(yva, m.predict_proba(Xva)[:, 1])

rows = []
for name, grid in GRIDS.items():
    keys = list(grid)
    space = [dict(zip(keys, v)) for v in itertools.product(*grid.values())]
    sample = random.sample(space, min(N_CONFIGS, len(space)))
    configs = [('current', CURRENT[name])] + [('search', c) for c in sample]
    for tag, p in configs:
        auc = fit_eval(name, p)
        rows.append(dict(model=name, tag=tag, val_auroc=auc, params=json.dumps(p)))
        print(f'{name:12s} {tag:8s} {auc:.4f} {p}')
    pd.DataFrame(rows).to_csv(OUT, index=False)

res = pd.DataFrame(rows)
for name, g in res.groupby('model'):
    cur = g.loc[g.tag == 'current', 'val_auroc'].iloc[0]
    best = g.loc[g.tag == 'search'].sort_values('val_auroc', ascending=False).iloc[0]
    print(f'\n{name}: current {cur:.4f}  best of {int((g.tag=="search").sum())} '
          f'{best.val_auroc:.4f}  gain {best.val_auroc - cur:+.4f}\n  {best.params}')