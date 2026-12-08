"""
Tier 3 — Supervised classification (LightGBM).

Trained on typology-labelled accounts.  Class imbalance is handled with
`is_unbalance=True` so LightGBM re-weights the minority class internally.

Evaluation is done on a held-out stratified 30 % test split.
The full-dataset probability scores (`prob_all`) are used downstream for
metrics and dashboard display.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

from .features import FEATURE_COLS

LGBM_PARAMS: dict = {
    "objective":     "binary",
    "metric":        "auc",
    "num_leaves":    31,
    "learning_rate": 0.05,
    "n_estimators":  300,
    "is_unbalance":  True,
    "random_state":  42,
    "verbose":       -1,
    "n_jobs":        -1,
}


def train_evaluate(
    features: pd.DataFrame,
    test_size: float = 0.30,
) -> dict:
    """
    Train LightGBM on labelled accounts and evaluate on test split.

    Returns
    -------
    dict with keys:
      model, prob_all (full-dataset scores), prob_test, y_test,
      test_indices, feature_importance, auc_roc, avg_precision
    """
    if not HAS_LGB:
        raise ImportError(
            "lightgbm not installed.  Run:  pip install lightgbm"
        )

    X   = features[FEATURE_COLS].fillna(0.0).values
    y   = features["is_bad"].values
    idx = features.index.values

    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
        X, y, idx, test_size=test_size, stratify=y, random_state=42
    )

    model = lgb.LGBMClassifier(**LGBM_PARAMS)
    model.fit(X_tr, y_tr)

    prob_te  = model.predict_proba(X_te)[:, 1]
    prob_all = model.predict_proba(X)[:, 1]

    auc = float(roc_auc_score(y_te, prob_te))
    ap  = float(average_precision_score(y_te, prob_te))

    importance = dict(zip(FEATURE_COLS, model.feature_importances_))

    return {
        "model":              model,
        "prob_all":           prob_all,
        "prob_test":          prob_te,
        "y_test":             y_te,
        "test_indices":       idx_te,
        "feature_importance": importance,
        "auc_roc":            auc,
        "avg_precision":      ap,
        "params":             LGBM_PARAMS,
    }
