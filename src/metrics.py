"""
AML-specific evaluation metrics.

Metrics
-------
recall          : fraction of true bad actors alerted  (typology coverage)
fpr             : fraction of clean accounts alerted    (false positive rate)
precision       : fraction of alerted accounts that are truly bad
alerts_per_tp   : total alerts / true positives  (investigator productivity proxy)
                  — lower is better; = 1 / precision
prec_at_budget  : precision when flagging exactly budget_pct * N accounts
                  sorted by descending risk score
typology_coverage : per-typology recall dict
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_metrics(
    features: pd.DataFrame,
    scores: np.ndarray,
    threshold: float | None = None,
    budget_pct: float = 0.05,
    model_name: str = "model",
) -> dict:
    """
    Compute AML evaluation metrics.

    Parameters
    ----------
    features    : account-level DataFrame with 'is_bad' and 'typology' columns
    scores      : continuous risk scores, length == len(features) (higher = more suspicious)
    threshold   : decision threshold for hard alerts; if None, use budget_pct to derive
    budget_pct  : fraction of accounts to alert on (default 5 %)
    model_name  : string label for the model

    Returns
    -------
    dict of scalar metrics + typology_coverage sub-dict
    """
    y_true     = features["is_bad"].values
    typologies = features["typology"].values
    n          = len(y_true)

    # ── Set threshold from budget if not provided ─────────────────
    n_alerts_budget = max(int(n * budget_pct), 1)
    score_sorted    = np.sort(scores)[::-1]
    thr_budget      = float(score_sorted[n_alerts_budget - 1])

    if threshold is None:
        threshold = thr_budget

    alerts = (scores >= threshold).astype(int)

    # ── Confusion matrix ──────────────────────────────────────────
    tp = int(np.sum((alerts == 1) & (y_true == 1)))
    fp = int(np.sum((alerts == 1) & (y_true == 0)))
    fn = int(np.sum((alerts == 0) & (y_true == 1)))
    tn = int(np.sum((alerts == 0) & (y_true == 0)))

    total_bad   = int(np.sum(y_true == 1))
    total_clean = int(np.sum(y_true == 0))
    total_alrt  = tp + fp

    recall    = tp / max(total_bad,   1)
    fpr       = fp / max(total_clean, 1)
    precision = tp / max(total_alrt,  1)

    # Investigator productivity: alerts per true positive (lower = better)
    alerts_per_tp = total_alrt / max(tp, 1)

    # ── Precision @ fixed budget ──────────────────────────────────
    top_idx        = np.argsort(scores)[::-1][:n_alerts_budget]
    prec_at_budget = float(y_true[top_idx].mean())

    # ── Per-typology coverage ─────────────────────────────────────
    typology_coverage: dict[str, float | None] = {}
    for typ in ["structuring", "rapid_movement", "fan_in", "fan_out"]:
        mask = typologies == typ
        if mask.sum() == 0:
            typology_coverage[typ] = None
        else:
            tp_typ = int(np.sum((alerts == 1) & mask))
            typology_coverage[typ] = tp_typ / mask.sum()

    return {
        "model":             model_name,
        "threshold":         float(threshold),
        "total_alerts":      total_alrt,
        "total_bad":         total_bad,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "recall":            recall,
        "fpr":               fpr,
        "precision":         precision,
        "alerts_per_tp":     alerts_per_tp,
        "prec_at_budget":    prec_at_budget,
        "budget_pct":        budget_pct,
        "typology_coverage": typology_coverage,
    }


def metrics_to_df(metrics_list: list[dict]) -> pd.DataFrame:
    """Flatten a list of compute_metrics() results into a DataFrame."""
    rows = []
    for m in metrics_list:
        row = {k: v for k, v in m.items() if k != "typology_coverage"}
        for typ, cov in m.get("typology_coverage", {}).items():
            row[f"coverage_{typ}"] = cov
        rows.append(row)
    return pd.DataFrame(rows)
