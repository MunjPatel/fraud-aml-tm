"""Tests for synthetic AML data generator."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import numpy as np
import pandas as pd
from src.data_generator import AMLConfig, generate_data


@pytest.fixture(scope="module")
def data_small():
    cfg = AMLConfig(n_accounts=400, n_days=30, seed=99)
    return generate_data(cfg)


class TestDataGenerator:

    def test_account_count(self, data_small):
        accounts, _ = data_small
        assert len(accounts) == 400

    def test_all_typologies_present(self, data_small):
        accounts, _ = data_small
        expected = {"clean", "structuring", "rapid_movement", "fan_in", "fan_out"}
        assert expected.issubset(set(accounts["typology"].unique()))

    def test_is_bad_consistent_with_typology(self, data_small):
        accounts, _ = data_small
        assert ((accounts["is_bad"] == 1) == (accounts["typology"] != "clean")).all()

    def test_no_negative_amounts(self, data_small):
        _, txns = data_small
        assert (txns["amount"] > 0).all()

    def test_direction_values(self, data_small):
        _, txns = data_small
        assert set(txns["direction"].unique()).issubset({"credit", "debit"})

    def test_account_ids_in_txns(self, data_small):
        accounts, txns = data_small
        assert set(txns["account_id"].unique()).issubset(set(accounts["account_id"]))

    def test_unique_txn_ids(self, data_small):
        _, txns = data_small
        assert txns["txn_id"].nunique() == len(txns)

    def test_structuring_amounts(self, data_small):
        """Injected structuring txns must be in [$8,500, $10,000)."""
        _, txns = data_small
        struct = txns[txns["txn_type"] == "structuring"]
        if len(struct) > 0:
            assert (struct["amount"] >= 8_500).all()
            assert (struct["amount"] < 10_000).all()

    def test_rapid_in_out_amounts(self, data_small):
        """rapid_out amount should be < rapid_in amount (% taken away)."""
        _, txns = data_small
        rapid_in  = txns[txns["txn_type"] == "rapid_in"]["amount"].values
        rapid_out = txns[txns["txn_type"] == "rapid_out"]["amount"].values
        if len(rapid_in) > 0 and len(rapid_out) > 0:
            assert rapid_in.mean() > rapid_out.mean()

    def test_seed_reproducibility(self):
        cfg = AMLConfig(n_accounts=100, n_days=10, seed=7)
        acc1, txns1 = generate_data(cfg)
        acc2, txns2 = generate_data(cfg)
        assert list(acc1["typology"]) == list(acc2["typology"])
        assert len(txns1) == len(txns2)

    def test_bad_actor_rate_in_range(self, data_small):
        accounts, _ = data_small
        rate = accounts["is_bad"].mean()
        # Total bad pct is structuring+rapid+fan_in+fan_out ≈ 7%
        assert 0.03 <= rate <= 0.15

    def test_txn_dates_within_window(self, data_small):
        """All transaction dates should be within [start, start+90d)."""
        _, txns = data_small
        # 30-day window for small fixture
        start = pd.Timestamp("2026-01-01")
        end   = start + pd.Timedelta(days=30)
        assert (txns["txn_date"] >= start).all()
        assert (txns["txn_date"] < end + pd.Timedelta(days=1)).all()
