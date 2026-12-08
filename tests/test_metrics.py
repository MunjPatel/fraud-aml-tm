"""Tests for AML evaluation metrics."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import numpy as np
import pandas as pd
from src.metrics import compute_metrics, metrics_to_df


@pytest.fixture
def toy():
    """100-account toy: 10 bad (5 structuring, 5 fan_in), 90 clean."""
    n = 100
    return pd.DataFrame({
        "account_id": [f"ACC{i:03d}" for i in range(n)],
        "is_bad":     [1] * 10 + [0] * 90,
        "typology":   ["structuring"] * 5 + ["fan_in"] * 5 + ["clean"] * 90,
    })


class TestComputeMetrics:

    def test_perfect_oracle(self, toy):
        """Perfect oracle scores → recall=1, fpr=0, precision=1."""
        scores = toy["is_bad"].values.astype(float)
        m = compute_metrics(toy, scores, threshold=0.5)
        assert m["recall"]    == pytest.approx(1.0)
        assert m["fpr"]       == pytest.approx(0.0)
        assert m["precision"] == pytest.approx(1.0)

    def test_all_zero_scores_no_alerts(self, toy):
        scores = np.zeros(len(toy))
        m = compute_metrics(toy, scores, threshold=0.5)
        assert m["tp"]     == 0
        assert m["recall"] == pytest.approx(0.0)

    def test_budget_pct_controls_alert_count(self, toy):
        """budget_pct=0.10 → exactly 10 accounts alerted."""
        rng    = np.random.default_rng(1)
        scores = rng.random(len(toy))
        m = compute_metrics(toy, scores, budget_pct=0.10)
        assert m["total_alerts"] == 10

    def test_prec_at_budget_in_range(self, toy):
        rng    = np.random.default_rng(2)
        scores = rng.random(len(toy))
        m = compute_metrics(toy, scores, budget_pct=0.10)
        assert 0.0 <= m["prec_at_budget"] <= 1.0

    def test_typology_coverage_keys(self, toy):
        rng    = np.random.default_rng(3)
        scores = rng.random(len(toy))
        m = compute_metrics(toy, scores, budget_pct=0.10)
        assert "structuring"    in m["typology_coverage"]
        assert "fan_in"         in m["typology_coverage"]
        # typologies not in toy → None
        assert m["typology_coverage"]["rapid_movement"] is None
        assert m["typology_coverage"]["fan_out"]        is None

    def test_alerts_per_tp_equals_inv_precision(self, toy):
        """alerts_per_tp == total_alerts / tp == 1 / precision (within float rounding)."""
        scores = toy["is_bad"].values.astype(float)
        m = compute_metrics(toy, scores, threshold=0.5)
        if m["tp"] > 0:
            expected = m["total_alerts"] / m["tp"]
            assert m["alerts_per_tp"] == pytest.approx(expected)

    def test_metrics_to_df_shape(self, toy):
        s1 = np.random.default_rng(1).random(len(toy))
        s2 = np.random.default_rng(2).random(len(toy))
        m1 = compute_metrics(toy, s1, model_name="M1")
        m2 = compute_metrics(toy, s2, model_name="M2")
        df = metrics_to_df([m1, m2])
        assert len(df) == 2
        assert "model" in df.columns
        assert "recall" in df.columns
        assert "fpr" in df.columns
        assert "prec_at_budget" in df.columns

    def test_coverage_perfect_scores_per_typology(self, toy):
        """With perfect scores, each typology should have 100% coverage."""
        scores = toy["is_bad"].values.astype(float)
        m = compute_metrics(toy, scores, threshold=0.5)
        for typ in ["structuring", "fan_in"]:
            assert m["typology_coverage"][typ] == pytest.approx(1.0)

    def test_fpr_zero_when_all_bad_flagged_precisely(self, toy):
        """If we flag exactly the 10 bad actors, FPR = 0."""
        scores = np.zeros(len(toy))
        # Give bad actors score 1.0
        is_bad = toy["is_bad"].values.astype(bool)
        scores[is_bad] = 1.0
        m = compute_metrics(toy, scores, threshold=0.5)
        assert m["fpr"] == pytest.approx(0.0)
        assert m["recall"] == pytest.approx(1.0)

    def test_model_name_preserved(self, toy):
        scores = np.random.default_rng(99).random(len(toy))
        m = compute_metrics(toy, scores, model_name="TestModel")
        assert m["model"] == "TestModel"
