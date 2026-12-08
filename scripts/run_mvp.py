"""
AML Transaction Monitoring Scenario Tuner — End-to-End Pipeline
================================================================
Run from project root:
    python scripts/run_mvp.py

Steps
-----
1. Generate synthetic accounts + transactions (5 K accounts, 4 typologies)
2. Engineer account-level behavioural features
3. Tier 1 — Apply scenario rules (baseline)
4. Tier 2 — IsolationForest unsupervised detection
5. Tier 3 — LightGBM supervised detection
6. Compute metrics: typology coverage, FPR, alerts/TP, precision@budget
7. Generate plots + RESEARCH_MEMO.md
8. Save meta.json
"""
from __future__ import annotations

import os
import sys
import json

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECTS_ROOT = os.path.dirname(os.path.dirname(PROJECT_ROOT))   # repo root/
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, PROJECTS_ROOT)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")

from src.data_generator  import AMLConfig, generate_data
from src.features        import engineer_features, FEATURE_COLS
from src.scenario_rules  import apply_rules, rule_coverage_report
from src.unsupervised    import train_evaluate as if_eval
from src.supervised      import train_evaluate as lgbm_eval
from src.metrics         import compute_metrics, metrics_to_df
from src.visualize       import (
    plot_metrics_comparison,
    plot_typology_coverage,
    plot_score_distributions,
    plot_feature_importance,
    plot_precision_recall_curves,
    plot_alerts_per_tp,
)
from src.memo import build_memo

DATA_DIR   = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
os.makedirs(DATA_DIR,   exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def main() -> None:
    print("=" * 65)
    print("  AML Transaction Monitoring Scenario Tuner")
    print("  BMO/PNC-style · 4 typologies · 3 detection tiers")
    print("=" * 65)

    # ── 1. Data generation ─────────────────────────────────────────
    print("\n[1/8] Generating synthetic data...")
    cfg = AMLConfig(n_accounts=5_000, n_days=90, seed=42)
    accounts, txns = generate_data(cfg)

    bad_rate = float(accounts["is_bad"].mean())
    print(f"  → {len(accounts):,} accounts | {len(txns):,} transactions")
    print(f"  → Bad actor rate: {bad_rate:.1%}")
    for typ in ["structuring", "rapid_movement", "fan_in", "fan_out"]:
        n_typ = int((accounts["typology"] == typ).sum())
        print(f"    {typ}: {n_typ} accounts ({n_typ/len(accounts):.1%})")

    accounts.to_csv(os.path.join(DATA_DIR, "accounts.csv"),     index=False)
    txns.to_csv    (os.path.join(DATA_DIR, "transactions.csv"), index=False)

    # ── 2. Feature engineering ─────────────────────────────────────
    print("\n[2/8] Engineering account-level features...")
    features = engineer_features(accounts, txns)
    features.to_csv(os.path.join(DATA_DIR, "features.csv"), index=False)
    print(f"  → {len(FEATURE_COLS)} features for {len(features):,} accounts")

    # Quick feature-level sanity check
    for feat in ["sub10k_cluster_max", "rapid_move_count",
                 "unique_senders_7d_max", "unique_recipients_7d_max"]:
        v_bad   = features.loc[features["is_bad"] == 1, feat].mean()
        v_clean = features.loc[features["is_bad"] == 0, feat].mean()
        print(f"  {feat:35s}: bad={v_bad:.2f}  clean={v_clean:.2f}")

    # ── 3. Scenario rules ──────────────────────────────────────────
    print("\n[3/8] Applying scenario rules (Tier 1 baseline)...")
    features_ruled = apply_rules(features)
    rule_scores    = features_ruled["rule_score"].values.astype(float)

    cov_rpt = rule_coverage_report(features_ruled)
    for _, row in cov_rpt.iterrows():
        print(f"  {row['rule']:30s}: {int(row['alerts'])} alerts "
              f"({row['alert_rate']:.1%} of accounts)")

    rule_metrics = compute_metrics(
        features, rule_scores,
        threshold=0.5,   # any rule fires
        budget_pct=0.05,
        model_name="Rules (Baseline)",
    )
    for typ, cov in rule_metrics["typology_coverage"].items():
        if cov is not None:
            print(f"  → {typ}: {cov:.1%} coverage")
    print(f"  → Recall={rule_metrics['recall']:.1%}  "
          f"FPR={rule_metrics['fpr']:.1%}  "
          f"Prec@5%={rule_metrics['prec_at_budget']:.1%}  "
          f"Alerts/TP={rule_metrics['alerts_per_tp']:.1f}")

    # ── 4. IsolationForest ─────────────────────────────────────────
    print("\n[4/8] Training IsolationForest (Tier 2 unsupervised)...")
    if_result  = if_eval(features)
    if_scores  = if_result["scores"]

    if_metrics = compute_metrics(
        features, if_scores,
        budget_pct=0.05,
        model_name="IsolationForest",
    )
    print(f"  → ROC-AUC: {if_result['auc_roc']:.3f}  "
          f"Avg-Precision: {if_result['avg_precision']:.3f}")
    print(f"  → Recall={if_metrics['recall']:.1%}  "
          f"FPR={if_metrics['fpr']:.1%}  "
          f"Prec@5%={if_metrics['prec_at_budget']:.1%}  "
          f"Alerts/TP={if_metrics['alerts_per_tp']:.1f}")

    # ── 5. LightGBM ────────────────────────────────────────────────
    print("\n[5/8] Training LightGBM (Tier 3 supervised)...")
    lgbm_result  = lgbm_eval(features)
    lgbm_scores  = lgbm_result["prob_all"]

    lgbm_metrics = compute_metrics(
        features, lgbm_scores,
        budget_pct=0.05,
        model_name="LightGBM",
    )
    print(f"  → ROC-AUC: {lgbm_result['auc_roc']:.3f}  "
          f"Avg-Precision: {lgbm_result['avg_precision']:.3f}")
    print(f"  → Recall={lgbm_metrics['recall']:.1%}  "
          f"FPR={lgbm_metrics['fpr']:.1%}  "
          f"Prec@5%={lgbm_metrics['prec_at_budget']:.1%}  "
          f"Alerts/TP={lgbm_metrics['alerts_per_tp']:.1f}")

    # ── 6. Metrics summary ─────────────────────────────────────────
    print("\n[6/8] Summarising metrics...")
    all_metrics = [rule_metrics, if_metrics, lgbm_metrics]
    metrics_df  = metrics_to_df(all_metrics)
    metrics_df.to_csv(os.path.join(OUTPUT_DIR, "metrics_summary.csv"), index=False)
    display_cols = ["model", "recall", "fpr", "alerts_per_tp", "prec_at_budget"]
    print(metrics_df[display_cols].to_string(index=False))

    # ── 7. Plots ───────────────────────────────────────────────────
    print("\n[7/8] Generating plots...")
    plot_metrics_comparison    (metrics_df, OUTPUT_DIR)
    plot_typology_coverage     (all_metrics, OUTPUT_DIR)
    plot_score_distributions   (features, rule_scores, if_scores, lgbm_scores, OUTPUT_DIR)
    plot_feature_importance    (lgbm_result["feature_importance"], OUTPUT_DIR)
    plot_precision_recall_curves(features, if_scores, lgbm_scores, OUTPUT_DIR)
    plot_alerts_per_tp         (metrics_df, OUTPUT_DIR)

    # ── 8. RESEARCH_MEMO.md + meta.json ───────────────────────────
    print("\n[8/8] Writing RESEARCH_MEMO.md and meta.json...")
    memo_text = build_memo(
        metrics_list     = all_metrics,
        n_accounts       = len(accounts),
        n_transactions   = len(txns),
        bad_actor_rate   = bad_rate,
        auc_unsupervised = if_result["auc_roc"],
        auc_supervised   = lgbm_result["auc_roc"],
        ap_supervised    = lgbm_result["avg_precision"],
        feature_importance = lgbm_result["feature_importance"],
        cfg              = cfg,
    )
    memo_path = os.path.join(OUTPUT_DIR, "RESEARCH_MEMO.md")
    with open(memo_path, "w", encoding="utf-8") as fh:
        fh.write(memo_text)
    print(f"  → Memo saved: {memo_path}")

    # Serialise None values in typology_coverage as null
    def _serialise(m: dict) -> dict:
        tc = {}
        for k, v in m.get("typology_coverage", {}).items():
            tc[k] = float(v) if v is not None else None
        out = {k: v for k, v in m.items() if k != "typology_coverage"}
        out["typology_coverage"] = tc
        return out

    meta: dict = {
        "n_accounts":              int(len(accounts)),
        "n_transactions":          int(len(txns)),
        "bad_actor_rate":          float(bad_rate),
        "if_auc_roc":              float(if_result["auc_roc"]),
        "lgbm_auc_roc":            float(lgbm_result["auc_roc"]),
        "lgbm_avg_precision":      float(lgbm_result["avg_precision"]),
        "rules_recall":            float(rule_metrics["recall"]),
        "if_recall":               float(if_metrics["recall"]),
        "lgbm_recall":             float(lgbm_metrics["recall"]),
        "rules_fpr":               float(rule_metrics["fpr"]),
        "if_fpr":                  float(if_metrics["fpr"]),
        "lgbm_fpr":                float(lgbm_metrics["fpr"]),
        "rules_prec_at_budget":    float(rule_metrics["prec_at_budget"]),
        "if_prec_at_budget":       float(if_metrics["prec_at_budget"]),
        "lgbm_prec_at_budget":     float(lgbm_metrics["prec_at_budget"]),
        "rules_alerts_per_tp":     float(rule_metrics["alerts_per_tp"]),
        "if_alerts_per_tp":        float(if_metrics["alerts_per_tp"]),
        "lgbm_alerts_per_tp":      float(lgbm_metrics["alerts_per_tp"]),
        "typology_coverage_rules": {
            k: (float(v) if v is not None else None)
            for k, v in rule_metrics["typology_coverage"].items()
        },
        "typology_coverage_if":    {
            k: (float(v) if v is not None else None)
            for k, v in if_metrics["typology_coverage"].items()
        },
        "typology_coverage_lgbm":  {
            k: (float(v) if v is not None else None)
            for k, v in lgbm_metrics["typology_coverage"].items()
        },
    }
    meta_path = os.path.join(OUTPUT_DIR, "meta.json")
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print(f"  → meta.json saved: {meta_path}")

    print("\n" + "=" * 65)
    print("  BEST MODEL: LightGBM")
    print(f"  ROC-AUC             : {lgbm_result['auc_roc']:.3f}")
    print(f"  Avg Precision       : {lgbm_result['avg_precision']:.3f}")
    print(f"  Precision@5% Budget : {lgbm_metrics['prec_at_budget']:.1%}")
    print(f"  Recall              : {lgbm_metrics['recall']:.1%}")
    print(f"  FPR                 : {lgbm_metrics['fpr']:.1%}")
    print(f"  Alerts / TP         : {lgbm_metrics['alerts_per_tp']:.1f}")
    print("=" * 65)
    print(f"  Outputs : {OUTPUT_DIR}")
    print(f"  Data    : {DATA_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    main()
