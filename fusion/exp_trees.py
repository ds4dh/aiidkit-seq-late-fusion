"""Training of the tree-based comparison models: XGBoost, LightGBM and random forest.

Each patient-month is one sample.
It is described by the baseline predictors and the longitudinal predictors of that patient-month.
One model is trained per seed, and validation and test predictions are saved.
"""

import os
import joblib
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

from fusion_config import (
    TRAIN_CSV, VAL_CSV, TEST_CSV, TARGET_COL, SEEDS,
    PATIENT_KEY, TIME_STEP,
    STATIC_FEATURES, DYNAMIC_FEATURES,
    OUT_TREES, USE_CLASS_WEIGHTING_TREE,
)
from data import load_flat
from train import set_seed
from io_utils import save_predictions


# Models

def _build_xgb(seed, scale_pos):
    return xgb.XGBClassifier(
        n_estimators=500, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=scale_pos, eval_metric='auc',
        early_stopping_rounds=20,
        verbosity=0, tree_method='hist', device='cpu',
        random_state=seed)


def _build_lgb(seed, scale_pos):
    return lgb.LGBMClassifier(
        n_estimators=500, max_depth=5, learning_rate=0.05,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        scale_pos_weight=scale_pos, metric='auc',
        random_state=seed)


def _build_rf(seed):
    rf_class_weight = 'balanced_subsample' if USE_CLASS_WEIGHTING_TREE else None
    return RandomForestClassifier(
        n_estimators=300, max_depth=10, n_jobs=-1,
        class_weight=rf_class_weight, random_state=seed)


def _fit_model(model, model_name, Xtr, y_tr, Xval, y_val):
    """Fit a model; XGBoost and LightGBM use early stopping on validation AUROC."""
    if model_name == 'XGBoost':
        model.fit(Xtr, y_tr, eval_set=[(Xval, y_val)], verbose=False)
    elif model_name == 'LightGBM':
        model.fit(Xtr, y_tr,
                  eval_set=[(Xval, y_val)],
                  callbacks=[lgb.early_stopping(20, verbose=False),
                             lgb.log_evaluation(-1)])
    else:
        model.fit(Xtr, y_tr)
    return model


# Main

def main():
    out_dir = OUT_TREES
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'saved_models'), exist_ok=True)

    print(f"\n{'='*65}")
    print(f"  Tree-based models — XGBoost / LightGBM / RandomForest")
    print(f"  Seeds = {SEEDS}")
    print(f"{'='*65}\n")

    print("── Loading flat data ──")
    df_train, scaler_flat, _, _ = load_flat(TRAIN_CSV)
    df_val,   _,           _, _ = load_flat(VAL_CSV,  scaler=scaler_flat)
    df_test,  _,           _, _ = load_flat(TEST_CSV, scaler=scaler_flat)

    static_feat  = [f for f in STATIC_FEATURES  if f in df_train.columns]
    dynamic_feat = [f for f in DYNAMIC_FEATURES if f in df_train.columns]
    all_feat = static_feat + dynamic_feat

    y_tr = df_train[TARGET_COL].values
    scale_pos = ((y_tr == 0).sum() / (y_tr == 1).sum()) if USE_CLASS_WEIGHTING_TREE else 1.0
    print(f"  USE_CLASS_WEIGHTING={USE_CLASS_WEIGHTING_TREE}  →  scale_pos_weight={scale_pos:.3f}")

    Xtr  = df_train[all_feat].values
    Xval = df_val[all_feat].values
    Xte  = df_test[all_feat].values
    y_val = df_val[TARGET_COL].values
    y_te  = df_test[TARGET_COL].values
    pk_val = df_val[PATIENT_KEY].tolist()
    ts_val = df_val[TIME_STEP].tolist()
    pk_te  = df_test[PATIENT_KEY].tolist()
    ts_te  = df_test[TIME_STEP].tolist()

    MODEL_FAMILIES = ['XGBoost', 'LightGBM', 'RandomForest']

    for model_name in MODEL_FAMILIES:
        print(f"\n══ {model_name} ══")

        for seed in SEEDS:
            set_seed(seed)
            print(f"  [{model_name}] Seed {seed}  (n_features={Xtr.shape[1]})")

            if model_name == 'XGBoost':
                m = _build_xgb(seed, scale_pos)
            elif model_name == 'LightGBM':
                m = _build_lgb(seed, scale_pos)
            else:
                m = _build_rf(seed)

            m = _fit_model(m, model_name, Xtr, y_tr, Xval, y_val)

            val_probs = m.predict_proba(Xval)[:, 1]
            te_probs  = m.predict_proba(Xte)[:, 1]

            joblib.dump(m, os.path.join(out_dir, 'saved_models',
                                        f'{model_name}_seed{seed}.pkl'))

            save_predictions(pk_val, ts_val, y_val, val_probs,
                             config_name=model_name, seed=seed,
                             output_dir=out_dir, split='val')
            save_predictions(pk_te, ts_te, y_te, te_probs,
                             config_name=model_name, seed=seed,
                             output_dir=out_dir)

    print(f"\n  All outputs saved to: {out_dir}/\n")


if __name__ == '__main__':
    main()