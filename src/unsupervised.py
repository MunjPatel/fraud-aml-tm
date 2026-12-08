"""
Tier 2 — Unsupervised anomaly detection (IsolationForest).

No labels required at training time; suitable for emerging typologies
where historical SAR data does not yet exist.

Design notes
------------
* Features are standard-scaled before fitting (IF is not scale-invariant
  when features have very different magnitudes).
* `contamination` controls the fraction of accounts labelled anomalous by
  the model.  Set to 0.10 (10 %) here; in production calibrate against the
  investigative capacity budget.
* Returned `scores`: higher value = more anomalous (we negate IF's
  decision_function so the direction is consistent with LightGBM probabilities).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_COLS

IF_PARAMS: dict = {
    "n_estimators": 200,
    "contamination": 0.10,
    "random_state": 42,
    "n_jobs": -1,
}


def train_evaluate(features: pd.DataFrame) -> dict:
    """
    Fit IsolationForest on all accounts.

    Returns
    -------
    dict with keys:
      model, scaler, scores (array, len=n_accounts),
      labels (0/1), auc_roc, avg_precision
    """
    X = features[FEATURE_COLS].fillna(0.0).values
    y = features["is_bad"].values

    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)

    clf = IsolationForest(**IF_PARAMS)
    clf.fit(X_sc)

    # decision_function: lower = more anomalous → negate for "suspicion score"
    scores = -clf.decision_function(X_sc)
    labels = (clf.predict(X_sc) == -1).astype(int)

    auc  = float(roc_auc_score(y, scores))
    ap   = float(average_precision_score(y, scores))

    return {
        "model":          clf,
        "scaler":         scaler,
        "scores":         scores,
        "labels":         labels,
        "auc_roc":        auc,
        "avg_precision":  ap,
        "params":         IF_PARAMS,
    }
