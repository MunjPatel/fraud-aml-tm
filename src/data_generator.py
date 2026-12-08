"""
Synthetic AML transaction data generator.

Generates 5 K accounts × 90 simulated days with four injected typologies:
  - structuring (smurfing)  : multiple deposits just below CTR $10 K threshold
  - rapid_movement          : large credit quickly followed by large debit
  - fan_in  (mule receive)  : many unique senders → single large withdrawal
  - fan_out (mule send)     : single large deposit → many unique disbursements
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class AMLConfig:
    n_accounts: int = 5_000
    n_days: int = 90
    seed: int = 42
    start_date: str = "2026-01-01"
    # typology prevalence
    structuring_pct: float = 0.025
    rapid_move_pct: float = 0.015
    fan_in_pct: float = 0.015
    fan_out_pct: float = 0.015
    # normal transaction intensity (avg per day per account)
    normal_txn_rate: float = 0.4


def generate_data(cfg: AMLConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns
    -------
    accounts : DataFrame
        account_id, account_type, open_days_ago, risk_tier, typology, is_bad
    transactions : DataFrame
        txn_id, account_id, txn_date, amount, direction, counterparty_id, txn_type
    """
    if cfg is None:
        cfg = AMLConfig()

    rng = np.random.default_rng(cfg.seed)
    start = pd.Timestamp(cfg.start_date)
    n = cfg.n_accounts

    # ── Assign typologies ─────────────────────────────────────────
    n_struct = int(n * cfg.structuring_pct)
    n_rapid  = int(n * cfg.rapid_move_pct)
    n_fan_in = int(n * cfg.fan_in_pct)
    n_fan_out = int(n * cfg.fan_out_pct)
    n_clean = n - n_struct - n_rapid - n_fan_in - n_fan_out

    typologies = np.array(
        ["clean"] * n_clean
        + ["structuring"] * n_struct
        + ["rapid_movement"] * n_rapid
        + ["fan_in"] * n_fan_in
        + ["fan_out"] * n_fan_out
    )
    rng.shuffle(typologies)

    accounts = pd.DataFrame(
        {
            "account_id": [f"ACC{i:05d}" for i in range(n)],
            "account_type": rng.choice(
                ["checking", "savings", "business"], size=n, p=[0.5, 0.3, 0.2]
            ),
            "open_days_ago": rng.integers(30, 1825, size=n),
            "risk_tier": rng.choice(
                ["low", "medium", "high"], size=n, p=[0.6, 0.3, 0.1]
            ),
            "typology": typologies,
            "is_bad": (typologies != "clean").astype(int),
        }
    )

    # ── Counterparty pool ─────────────────────────────────────────
    # Two pools: large (normal txns) + small (fan-in/fan-out burst)
    cpty_large = np.array([f"CPTY{i:05d}" for i in range(3_000)])
    cpty_small = np.array([f"CPTY{i:05d}" for i in range(500)])   # unique senders/recipients

    # ── Generate transactions ─────────────────────────────────────
    all_rows: list[dict] = []
    for _, acc in accounts.iterrows():
        rows = _gen_account_txns(acc, cfg, rng, start, cpty_large, cpty_small)
        all_rows.extend(rows)

    txns = pd.DataFrame(all_rows)
    txns.insert(0, "txn_id", [f"TXN{i:08d}" for i in range(len(txns))])
    txns = txns.sort_values(["account_id", "txn_date"]).reset_index(drop=True)

    return accounts.reset_index(drop=True), txns


# ─────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────

def _gen_account_txns(
    acc: pd.Series,
    cfg: AMLConfig,
    rng: np.random.Generator,
    start: pd.Timestamp,
    cpty_large: np.ndarray,
    cpty_small: np.ndarray,
) -> list[dict]:
    rows: list[dict] = []
    n_days = cfg.n_days

    # ── Background (normal) transactions ──────────────────────────
    n_bg = int(rng.poisson(n_days * cfg.normal_txn_rate))
    for _ in range(n_bg):
        day = int(rng.integers(0, n_days))
        amt = float(np.clip(rng.lognormal(6.0, 1.2), 50.0, 25_000.0))
        rows.append(
            {
                "account_id": acc["account_id"],
                "txn_date": start + pd.Timedelta(days=day),
                "amount": round(amt, 2),
                "direction": rng.choice(["credit", "debit"]),
                "counterparty_id": str(rng.choice(cpty_large)),
                "txn_type": "normal",
            }
        )

    # ── Injected typology ─────────────────────────────────────────
    typ = acc["typology"]

    if typ == "structuring":
        # 2-4 windows × 3-5 sub-$10 K deposits
        n_windows = int(rng.integers(2, 5))
        for _ in range(n_windows):
            w_start = int(rng.integers(0, max(n_days - 10, 1)))
            n_txns = int(rng.integers(3, 6))
            same_cpty = str(rng.choice(cpty_large))
            for t in range(n_txns):
                day = w_start + int(rng.integers(0, 10))
                rows.append(
                    {
                        "account_id": acc["account_id"],
                        "txn_date": start + pd.Timedelta(days=day),
                        "amount": round(float(rng.uniform(8_500.0, 9_990.0)), 2),
                        "direction": "credit",
                        "counterparty_id": same_cpty,
                        "txn_type": "structuring",
                    }
                )

    elif typ == "rapid_movement":
        # 2-3 cycles: large credit then large debit within 2-48h
        n_cycles = int(rng.integers(2, 4))
        for _ in range(n_cycles):
            day = int(rng.integers(0, max(n_days - 3, 1)))
            large_in = round(float(rng.uniform(15_000.0, 60_000.0)), 2)
            lag_hours = int(rng.integers(2, 49))
            rows.append(
                {
                    "account_id": acc["account_id"],
                    "txn_date": start + pd.Timedelta(days=day),
                    "amount": large_in,
                    "direction": "credit",
                    "counterparty_id": str(rng.choice(cpty_large)),
                    "txn_type": "rapid_in",
                }
            )
            rows.append(
                {
                    "account_id": acc["account_id"],
                    "txn_date": (
                        start
                        + pd.Timedelta(days=day)
                        + pd.Timedelta(hours=lag_hours)
                    ),
                    "amount": round(large_in * float(rng.uniform(0.80, 0.98)), 2),
                    "direction": "debit",
                    "counterparty_id": str(rng.choice(cpty_large)),
                    "txn_type": "rapid_out",
                }
            )

    elif typ == "fan_in":
        # 1-2 episodes: 10-20 unique senders over 5-7 days → large withdrawal
        n_ep = int(rng.integers(1, 3))
        for _ in range(n_ep):
            ep_start = int(rng.integers(0, max(n_days - 10, 1)))
            n_senders = int(rng.integers(10, 20))
            # draw unique sender IDs
            sender_ids = rng.choice(cpty_small, size=n_senders, replace=False)
            for sid in sender_ids:
                day = ep_start + int(rng.integers(0, 7))
                rows.append(
                    {
                        "account_id": acc["account_id"],
                        "txn_date": start + pd.Timedelta(days=day),
                        "amount": round(float(rng.uniform(500.0, 3_000.0)), 2),
                        "direction": "credit",
                        "counterparty_id": str(sid),
                        "txn_type": "fan_in",
                    }
                )
            # large withdrawal after the episode
            rows.append(
                {
                    "account_id": acc["account_id"],
                    "txn_date": start
                    + pd.Timedelta(days=ep_start + int(rng.integers(7, 10))),
                    "amount": round(float(rng.uniform(10_000.0, 40_000.0)), 2),
                    "direction": "debit",
                    "counterparty_id": str(rng.choice(cpty_large)),
                    "txn_type": "fan_in_withdrawal",
                }
            )

    elif typ == "fan_out":
        # 1-2 episodes: large deposit → 10-20 unique recipients over 2-3 days
        n_ep = int(rng.integers(1, 3))
        for _ in range(n_ep):
            ep_start = int(rng.integers(0, max(n_days - 5, 1)))
            large_in = round(float(rng.uniform(20_000.0, 80_000.0)), 2)
            rows.append(
                {
                    "account_id": acc["account_id"],
                    "txn_date": start + pd.Timedelta(days=ep_start),
                    "amount": large_in,
                    "direction": "credit",
                    "counterparty_id": str(rng.choice(cpty_large)),
                    "txn_type": "fan_out_deposit",
                }
            )
            n_recip = int(rng.integers(10, 20))
            recip_ids = rng.choice(cpty_small, size=n_recip, replace=False)
            for rid in recip_ids:
                day = ep_start + int(rng.integers(0, 3))
                rows.append(
                    {
                        "account_id": acc["account_id"],
                        "txn_date": start + pd.Timedelta(days=day),
                        "amount": round(float(rng.uniform(500.0, 5_000.0)), 2),
                        "direction": "debit",
                        "counterparty_id": str(rid),
                        "txn_type": "fan_out",
                    }
                )

    return rows
