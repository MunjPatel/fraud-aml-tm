"""
Account-level feature engineering from raw transaction data.

Each feature is designed to surface one or more AML typologies:
  sub10k_cluster_max        → structuring
  rapid_move_count          → rapid movement
  unique_senders_7d_max     → fan-in
  unique_recipients_7d_max  → fan-out
  (plus general behavioural features used by IF and LGBM)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLS = [
    "txn_count",
    "credit_count",
    "debit_count",
    "credit_debit_ratio",
    "avg_amount",
    "max_amount",
    "std_amount",
    "total_volume",
    "sub10k_cluster_max",          # structuring signal
    "rapid_move_count",            # rapid movement signal
    "unique_senders_7d_max",       # fan-in signal
    "unique_recipients_7d_max",    # fan-out signal
    "unique_counterparty_count",
    "avg_lag_days",
    "open_days_ago",
]


def engineer_features(
    accounts: pd.DataFrame, txns: pd.DataFrame
) -> pd.DataFrame:
    """
    Returns account-level feature DataFrame.
    Columns: account_id + is_bad + typology + FEATURE_COLS.
    """
    base = accounts[["account_id", "open_days_ago", "is_bad", "typology"]].copy()

    agg = _basic_aggregates(txns)
    df = base.merge(agg, on="account_id", how="left")

    df = df.merge(_structuring_feature(txns), on="account_id", how="left")
    df = df.merge(_rapid_movement_feature(txns), on="account_id", how="left")
    df = df.merge(_fan_in_feature(txns), on="account_id", how="left")
    df = df.merge(_fan_out_feature(txns), on="account_id", how="left")

    for col in FEATURE_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(0.0)

    return df.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────
# Aggregation helpers
# ─────────────────────────────────────────────────────────────────

def _basic_aggregates(txns: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for acc_id, grp in txns.groupby("account_id"):
        credit = grp[grp["direction"] == "credit"]
        debit  = grp[grp["direction"] == "debit"]
        rows.append(
            {
                "account_id": acc_id,
                "txn_count": len(grp),
                "credit_count": len(credit),
                "debit_count": len(debit),
                "credit_debit_ratio": len(credit) / max(len(debit), 1),
                "avg_amount": float(grp["amount"].mean()),
                "max_amount": float(grp["amount"].max()),
                "std_amount": float(grp["amount"].std()) if len(grp) > 1 else 0.0,
                "total_volume": float(grp["amount"].sum()),
                "unique_counterparty_count": int(grp["counterparty_id"].nunique()),
                "avg_lag_days": _avg_lag(grp),
            }
        )
    return pd.DataFrame(rows)


def _avg_lag(grp: pd.DataFrame) -> float:
    dates = grp["txn_date"].sort_values()
    if len(dates) < 2:
        return 0.0
    return float(dates.diff().dt.total_seconds().dropna().mean() / 86_400)


# ─────────────────────────────────────────────────────────────────
# Typology-specific features
# ─────────────────────────────────────────────────────────────────

def _structuring_feature(txns: pd.DataFrame) -> pd.DataFrame:
    """Max count of [$8K–$10K) credit txns in any rolling 10-day window."""
    sub10k = txns[
        (txns["direction"] == "credit")
        & (txns["amount"] >= 8_000)
        & (txns["amount"] < 10_000)
    ].copy()

    rows = []
    for acc_id, grp in sub10k.groupby("account_id"):
        dates = np.sort(grp["txn_date"].values.astype("datetime64[ns]"))
        rows.append(
            {
                "account_id": acc_id,
                "sub10k_cluster_max": _max_window_count(dates, window_days=10),
            }
        )
    if not rows:
        return pd.DataFrame(columns=["account_id", "sub10k_cluster_max"])
    return pd.DataFrame(rows)


def _rapid_movement_feature(txns: pd.DataFrame) -> pd.DataFrame:
    """Count of (credit ≥ $10K) → (debit ≥ 70% of credit within 48h) pairs."""
    rows = []
    for acc_id, grp in txns.groupby("account_id"):
        g = grp.sort_values("txn_date")
        credits = g[g["direction"] == "credit"]
        debits  = g[g["direction"] == "debit"]
        count = 0
        for _, cr in credits.iterrows():
            if cr["amount"] < 10_000:
                continue
            window_end = cr["txn_date"] + pd.Timedelta(hours=48)
            match = debits[
                (debits["txn_date"] > cr["txn_date"])
                & (debits["txn_date"] <= window_end)
                & (debits["amount"] >= 0.70 * cr["amount"])
            ]
            if len(match) > 0:
                count += 1
        rows.append({"account_id": acc_id, "rapid_move_count": count})
    if not rows:
        return pd.DataFrame(columns=["account_id", "rapid_move_count"])
    return pd.DataFrame(rows)


def _fan_in_feature(txns: pd.DataFrame) -> pd.DataFrame:
    """Max unique sender counterparties in any 7-day window (credit side)."""
    credits = txns[txns["direction"] == "credit"].copy()
    rows = []
    for acc_id, grp in credits.groupby("account_id"):
        rows.append(
            {
                "account_id": acc_id,
                "unique_senders_7d_max": _max_unique_cpty_window(grp, window_days=7),
            }
        )
    if not rows:
        return pd.DataFrame(columns=["account_id", "unique_senders_7d_max"])
    return pd.DataFrame(rows)


def _fan_out_feature(txns: pd.DataFrame) -> pd.DataFrame:
    """Max unique recipient counterparties in any 7-day window (debit side)."""
    debits = txns[txns["direction"] == "debit"].copy()
    rows = []
    for acc_id, grp in debits.groupby("account_id"):
        rows.append(
            {
                "account_id": acc_id,
                "unique_recipients_7d_max": _max_unique_cpty_window(grp, window_days=7),
            }
        )
    if not rows:
        return pd.DataFrame(columns=["account_id", "unique_recipients_7d_max"])
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────
# Sliding-window utilities  (O(n) two-pointer)
# ─────────────────────────────────────────────────────────────────

def _max_window_count(dates_ns: np.ndarray, window_days: int) -> int:
    """O(n) sliding window: max count of events in any [t, t+window_days] span."""
    if len(dates_ns) == 0:
        return 0
    dates_sorted = np.sort(dates_ns)
    td = np.timedelta64(window_days, "D")
    max_count = 0
    j = 0
    for i in range(len(dates_sorted)):
        while j < len(dates_sorted) and dates_sorted[j] - dates_sorted[i] <= td:
            j += 1
        max_count = max(max_count, j - i)
    return max_count


def _max_unique_cpty_window(grp: pd.DataFrame, window_days: int) -> int:
    """O(n) sliding window: max unique counterparties in any window_days span."""
    if len(grp) == 0:
        return 0
    g = grp.sort_values("txn_date").reset_index(drop=True)
    dates = g["txn_date"].values.astype("datetime64[ns]")
    cptys = g["counterparty_id"].values
    n = len(dates)
    td = np.timedelta64(window_days, "D")

    max_unique = 0
    j = 0
    window_counts: dict[str, int] = {}

    for i in range(n):
        # expand right
        while j < n and dates[j] - dates[i] <= td:
            cp = cptys[j]
            window_counts[cp] = window_counts.get(cp, 0) + 1
            j += 1
        max_unique = max(max_unique, len(window_counts))
        # shrink left
        cp = cptys[i]
        window_counts[cp] -= 1
        if window_counts[cp] == 0:
            del window_counts[cp]

    return max_unique
