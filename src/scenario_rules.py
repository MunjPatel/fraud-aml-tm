"""
Tier 1 — Deterministic Scenario Rules (AML baseline).

Four rules mapped 1-to-1 to the injected typologies.
Thresholds are calibrated conservatively to minimise FP on synthetic data;
in production they would be tuned per regulatory budget.

Rule catalogue
--------------
STR001_structuring    : sub10k_cluster_max ≥ 3
RMV001_rapid_movement : rapid_move_count   ≥ 1
MUL001_fan_in         : unique_senders_7d_max     ≥ 8
MUL002_fan_out        : unique_recipients_7d_max  ≥ 8
"""
from __future__ import annotations

import pandas as pd

# ── Rule definitions ──────────────────────────────────────────────
RULES: dict[str, dict] = {
    "STR001_structuring": {
        "feature": "sub10k_cluster_max",
        "threshold": 3,
        "description": "≥3 txns $8K–$10K in any 10-day window (structuring)",
    },
    "RMV001_rapid_movement": {
        "feature": "rapid_move_count",
        "threshold": 1,
        "description": "Large credit followed by ≥70% debit within 48h",
    },
    "MUL001_fan_in": {
        "feature": "unique_senders_7d_max",
        "threshold": 8,
        "description": "≥8 unique senders in any 7-day window (mule receive)",
    },
    "MUL002_fan_out": {
        "feature": "unique_recipients_7d_max",
        "threshold": 8,
        "description": "≥8 unique recipients in any 7-day window (mule send)",
    },
}


def apply_rules(features: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all rules to the features DataFrame.

    Adds columns:
      rule_<name>  (0/1 per rule)
      rule_score   (sum of fired rules, 0–4)
      rule_alert   (1 if any rule fires)
    """
    df = features.copy()
    for rule_name, rule in RULES.items():
        col = rule["feature"]
        thr = rule["threshold"]
        df[f"rule_{rule_name}"] = (
            (df[col] >= thr).astype(int) if col in df.columns else 0
        )

    rule_flag_cols = [f"rule_{r}" for r in RULES]
    df["rule_score"] = df[rule_flag_cols].sum(axis=1)
    df["rule_alert"] = (df["rule_score"] >= 1).astype(int)
    return df


def rule_coverage_report(ruled_df: pd.DataFrame) -> pd.DataFrame:
    """Return per-rule alert count and % of all accounts."""
    rows = []
    for rule_name, rule in RULES.items():
        col = f"rule_{rule_name}"
        if col in ruled_df.columns:
            n_alerts = int(ruled_df[col].sum())
            pct = n_alerts / max(len(ruled_df), 1)
            rows.append(
                {
                    "rule": rule_name,
                    "description": rule["description"],
                    "alerts": n_alerts,
                    "alert_rate": pct,
                }
            )
    return pd.DataFrame(rows)
