"""Tests for account-level feature engineering."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import numpy as np
import pandas as pd
from src.data_generator import AMLConfig, generate_data
from src.features import engineer_features, FEATURE_COLS, _max_window_count, _max_unique_cpty_window


@pytest.fixture(scope="module")
def feat_fixture():
    cfg = AMLConfig(n_accounts=600, n_days=90, seed=7)
    accounts, txns = generate_data(cfg)
    feats = engineer_features(accounts, txns)
    return feats, accounts


class TestFeatureEngineering:

    def test_all_feature_cols_present(self, feat_fixture):
        feats, _ = feat_fixture
        for col in FEATURE_COLS:
            assert col in feats.columns, f"Missing feature: {col}"

    def test_no_inf_values(self, feat_fixture):
        feats, _ = feat_fixture
        for col in FEATURE_COLS:
            if col in feats.columns:
                vals = feats[col].values
                assert not np.any(np.isinf(vals)), f"Inf found in {col}"

    def test_no_all_nan(self, feat_fixture):
        feats, _ = feat_fixture
        for col in FEATURE_COLS:
            if col in feats.columns:
                assert not feats[col].isna().all(), f"All NaN in {col}"

    def test_non_negative_counts(self, feat_fixture):
        feats, _ = feat_fixture
        for col in [
            "txn_count", "credit_count", "debit_count",
            "sub10k_cluster_max", "rapid_move_count",
            "unique_senders_7d_max", "unique_recipients_7d_max",
            "unique_counterparty_count",
        ]:
            if col in feats.columns:
                assert (feats[col] >= 0).all(), f"Negative values in {col}"

    def test_structuring_cluster_elevated(self, feat_fixture):
        feats, _ = feat_fixture
        assert "typology" in feats.columns
        struct = feats.loc[feats["typology"] == "structuring", "sub10k_cluster_max"]
        clean  = feats.loc[feats["typology"] == "clean",       "sub10k_cluster_max"]
        if len(struct) >= 3 and len(clean) >= 10:
            assert struct.mean() > clean.mean(), (
                f"Structuring sub10k_cluster_max ({struct.mean():.2f}) "
                f"not > clean ({clean.mean():.2f})"
            )

    def test_fan_in_senders_elevated(self, feat_fixture):
        feats, _ = feat_fixture
        fi    = feats.loc[feats["typology"] == "fan_in",  "unique_senders_7d_max"]
        clean = feats.loc[feats["typology"] == "clean",   "unique_senders_7d_max"]
        if len(fi) >= 3 and len(clean) >= 10:
            assert fi.mean() > clean.mean()

    def test_fan_out_recipients_elevated(self, feat_fixture):
        feats, _ = feat_fixture
        fo    = feats.loc[feats["typology"] == "fan_out", "unique_recipients_7d_max"]
        clean = feats.loc[feats["typology"] == "clean",   "unique_recipients_7d_max"]
        if len(fo) >= 3 and len(clean) >= 10:
            assert fo.mean() > clean.mean()

    def test_rapid_move_elevated(self, feat_fixture):
        feats, _ = feat_fixture
        rm    = feats.loc[feats["typology"] == "rapid_movement", "rapid_move_count"]
        clean = feats.loc[feats["typology"] == "clean",          "rapid_move_count"]
        if len(rm) >= 3 and len(clean) >= 10:
            assert rm.mean() > clean.mean()

    def test_account_id_preserved(self, feat_fixture):
        feats, accounts = feat_fixture
        assert set(feats["account_id"]) == set(accounts["account_id"])


class TestSlidingWindowUtils:

    def test_max_window_count_empty(self):
        assert _max_window_count(np.array([], dtype="datetime64[ns]"), 10) == 0

    def test_max_window_count_single(self):
        dates = np.array(["2026-01-01"], dtype="datetime64[ns]")
        assert _max_window_count(dates, 10) == 1

    def test_max_window_count_cluster(self):
        """5 events within 10 days → max = 5."""
        dates = pd.to_datetime(
            ["2026-01-01", "2026-01-03", "2026-01-05",
             "2026-01-07", "2026-01-09"]
        ).values.astype("datetime64[ns]")
        assert _max_window_count(dates, 10) == 5

    def test_max_window_count_split(self):
        """Two clusters of 3 each separated by 20 days → max = 3."""
        dates = pd.to_datetime(
            ["2026-01-01", "2026-01-02", "2026-01-03",
             "2026-01-25", "2026-01-26", "2026-01-27"]
        ).values.astype("datetime64[ns]")
        assert _max_window_count(dates, 10) == 3

    def test_max_unique_cpty_window_basic(self):
        """3 unique counterparties in a 7-day window."""
        grp = pd.DataFrame({
            "txn_date":        pd.to_datetime(
                ["2026-01-01", "2026-01-02", "2026-01-04"]
            ),
            "counterparty_id": ["A", "B", "C"],
        })
        assert _max_unique_cpty_window(grp, window_days=7) == 3

    def test_max_unique_cpty_window_repeat(self):
        """Same counterparty repeated → unique count = 1."""
        grp = pd.DataFrame({
            "txn_date":        pd.to_datetime(
                ["2026-01-01", "2026-01-02", "2026-01-03"]
            ),
            "counterparty_id": ["A", "A", "A"],
        })
        assert _max_unique_cpty_window(grp, window_days=7) == 1

    def test_max_unique_cpty_window_empty(self):
        grp = pd.DataFrame(columns=["txn_date", "counterparty_id"])
        assert _max_unique_cpty_window(grp, window_days=7) == 0
