"""Tests for Tier 1 scenario rules."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import pandas as pd
import numpy as np
from src.data_generator import AMLConfig, generate_data
from src.features import engineer_features
from src.scenario_rules import apply_rules, rule_coverage_report, RULES


@pytest.fixture(scope="module")
def ruled_fixture():
    cfg = AMLConfig(n_accounts=500, n_days=90, seed=13)
    accounts, txns = generate_data(cfg)
    feats  = engineer_features(accounts, txns)
    ruled  = apply_rules(feats)
    return ruled, accounts


class TestScenarioRules:

    def test_rule_flag_cols_present(self, ruled_fixture):
        ruled, _ = ruled_fixture
        for rule_name in RULES:
            assert f"rule_{rule_name}" in ruled.columns, \
                f"Missing column rule_{rule_name}"

    def test_rule_score_col(self, ruled_fixture):
        ruled, _ = ruled_fixture
        assert "rule_score" in ruled.columns
        assert "rule_alert" in ruled.columns

    def test_rule_flags_binary(self, ruled_fixture):
        ruled, _ = ruled_fixture
        for rule_name in RULES:
            col = f"rule_{rule_name}"
            assert set(ruled[col].unique()).issubset({0, 1})

    def test_rule_alert_binary(self, ruled_fixture):
        ruled, _ = ruled_fixture
        assert set(ruled["rule_alert"].unique()).issubset({0, 1})

    def test_rule_score_range(self, ruled_fixture):
        ruled, _ = ruled_fixture
        assert ruled["rule_score"].min() >= 0
        assert ruled["rule_score"].max() <= len(RULES)

    def test_alert_consistent_with_score(self, ruled_fixture):
        ruled, _ = ruled_fixture
        # rule_alert = 1 iff rule_score >= 1
        assert ((ruled["rule_alert"] == 1) == (ruled["rule_score"] >= 1)).all()

    def test_structuring_rule_fires_more_on_bad(self, ruled_fixture):
        ruled, _ = ruled_fixture
        assert "typology" in ruled.columns
        struct_rate = ruled.loc[
            ruled["typology"] == "structuring", "rule_STR001_structuring"
        ].mean()
        clean_rate  = ruled.loc[
            ruled["typology"] == "clean", "rule_STR001_structuring"
        ].mean()
        # Structuring accounts should be flagged far more than clean ones
        assert struct_rate > clean_rate

    def test_fan_in_rule_fires_more_on_bad(self, ruled_fixture):
        ruled, _ = ruled_fixture
        fi_rate    = ruled.loc[ruled["typology"] == "fan_in",  "rule_MUL001_fan_in"].mean()
        clean_rate = ruled.loc[ruled["typology"] == "clean",   "rule_MUL001_fan_in"].mean()
        assert fi_rate > clean_rate

    def test_coverage_report_shape(self, ruled_fixture):
        ruled, _ = ruled_fixture
        rpt = rule_coverage_report(ruled)
        assert len(rpt) == len(RULES)
        assert "rule" in rpt.columns
        assert "alerts" in rpt.columns
        assert "alert_rate" in rpt.columns
