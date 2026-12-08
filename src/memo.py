"""
Model development memo for the AML Transaction Monitoring Scenario Tuner.

Suitable for model-risk governance skim (MRM / MRC / SR 11-7).
"""
from __future__ import annotations

import datetime
import pandas as pd


def build_memo(
    metrics_list: list[dict],
    n_accounts: int,
    n_transactions: int,
    bad_actor_rate: float,
    auc_unsupervised: float,
    auc_supervised: float,
    ap_supervised: float,
    feature_importance: dict,
    cfg,
) -> str:
    """Generate full RESEARCH_MEMO.md content (Markdown)."""

    best = max(metrics_list, key=lambda m: m["prec_at_budget"])

    # ── Typology coverage table ───────────────────────────────────
    typs  = ["structuring", "rapid_movement", "fan_in", "fan_out"]
    cov_rows = []
    for m in metrics_list:
        tc = m.get("typology_coverage", {})
        def _fmt(v): return f"{v:.0%}" if v is not None else "—"
        cov_rows.append(
            f"| {m['model']} | {_fmt(tc.get('structuring'))} "
            f"| {_fmt(tc.get('rapid_movement'))} "
            f"| {_fmt(tc.get('fan_in'))} "
            f"| {_fmt(tc.get('fan_out'))} |"
        )

    # ── Core metrics table ────────────────────────────────────────
    metric_rows = []
    for m in metrics_list:
        metric_rows.append(
            f"| {m['model']} "
            f"| {m['recall']:.1%} "
            f"| {m['fpr']:.1%} "
            f"| {m['alerts_per_tp']:.1f} "
            f"| {m['prec_at_budget']:.1%} |"
        )

    # ── Top-5 features ────────────────────────────────────────────
    top5 = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:5]
    top5_lines = "\n".join(
        f"  {i+1}. `{feat}` (importance = {imp:.0f})"
        for i, (feat, imp) in enumerate(top5)
    )

    memo = f"""\
# Model Development Memo — AML Transaction Monitoring Scenario Tuner

**Date:** {datetime.date.today().isoformat()}  
**Institution context:** BMO/PNC-style retail + commercial banking  
**Classification:** Internal / Model Risk Governance  
**Version:** v1.0 — Synthetic data proof-of-concept  

---

## 1. Executive Summary

This memo documents a three-tier AML transaction monitoring model suite evaluated on
a synthetic dataset of **{n_accounts:,} accounts × {n_transactions:,} transactions**
across 90 simulated days (start date 2026-01-01).

The dataset contains **{bad_actor_rate:.1%} bad actors** across four typologies.
The best-performing model (LightGBM) achieves **precision@5%-budget = {best['prec_at_budget']:.1%}**
versus the rules baseline.

---

## 2. Scenario Definitions

Four AML typologies are injected into the synthetic dataset:

| Typology | FINCEN/FATF Category | Injected Pattern |
|----------|---------------------|------------------|
| **Structuring** (smurfing) | Layering | 3–5 txns \\$8,500–\\$9,990 (credit) in any 10-day window |
| **Rapid Movement** | Layering | Credit ≥\\$10 K → debit ≥70 % of credit within 48 h |
| **Fan-In** (mule receive) | Placement → Layering | 10–20 unique senders in 7 days → single large debit |
| **Fan-Out** (mule send)   | Layering → Integration | Single large credit → 10–20 unique recipients in 2–3 days |

Prevalence: structuring {cfg.structuring_pct:.1%} · rapid_movement {cfg.rapid_move_pct:.1%}
· fan_in {cfg.fan_in_pct:.1%} · fan_out {cfg.fan_out_pct:.1%} of all accounts.

---

## 3. Modeling Approach

### Tier 1 — Deterministic Scenario Rules (Baseline)

Four rules mapped 1-to-1 to typologies.  Alert fires if **any** rule fires:

| Rule ID | Signal Feature | Threshold | Target Typology |
|---------|---------------|-----------|-----------------|
| STR001 | `sub10k_cluster_max` | ≥ 3 | Structuring |
| RMV001 | `rapid_move_count` | ≥ 1 | Rapid Movement |
| MUL001 | `unique_senders_7d_max` | ≥ 8 | Fan-In |
| MUL002 | `unique_recipients_7d_max` | ≥ 8 | Fan-Out |

Advantages: fully explainable, directly maps to regulatory typologies, easy audit trail.  
Limitations: rigid thresholds, no learning from data, misses novel sub-threshold obfuscation.

### Tier 2 — Unsupervised Anomaly Detection (IsolationForest)

- **Features:** {len(feature_importance)} account-level behavioural features (standard-scaled)
- **Model:** IsolationForest, n\\_estimators=200, contamination=0.10
- **ROC-AUC (full dataset):** {auc_unsupervised:.3f}

No labels required; suitable when SAR history is sparse or typologies are new.  
Score = negated decision\\_function (higher → more anomalous).

### Tier 3 — Supervised Classification (LightGBM)

- **Features:** {len(feature_importance)} features (identical to Tier 2)
- **Labels:** injected ground-truth typologies ({bad_actor_rate:.1%} positive rate)
- **Class imbalance:** `is_unbalance=True`
- **Train/test split:** 70 % / 30 %, stratified on `is_bad`
- **ROC-AUC (test set):** {auc_supervised:.3f}
- **Average Precision (test set):** {ap_supervised:.3f}

Top-5 features by split-gain importance:
{top5_lines}

---

## 4. Key Metrics

### Overall Performance (5 % alert budget)

| Model | Recall | FPR | Alerts/TP | Prec@5% Budget |
|-------|--------|-----|-----------|----------------|
{chr(10).join(metric_rows)}

> **Investigator Productivity Proxy:** Alerts per True Positive = 1 / Precision.
> Lower is better: a value of 5 means investigators review 5 accounts to find 1 genuine case.

### Typology Coverage (Recall per Typology)

| Model | Structuring | Rapid Movement | Fan-In | Fan-Out |
|-------|-------------|----------------|--------|---------|
{chr(10).join(cov_rows)}

---

## 5. Assumptions and Limitations

1. **Synthetic data only.**  Real transaction data has heavier-tailed amounts,
   correlated typologies, complex obfuscation (threshold-rounding, timing
   variation), and meaningful customer-relationship context.

2. **Label quality.**  Labels are injected deterministically.  Production SAR
   labels are noisy (investigator judgment, partial observability) and subject
   to survivorship bias (cases never escalated have no label).

3. **Static feature window.**  All features are computed over the full 90-day
   window.  Production systems use rolling windows with concept-drift awareness
   and recency weighting.

4. **No network/graph features.**  Mule chains and layering schemes often span
   multiple accounts.  Graph-based features (PageRank, community size,
   transaction-flow betweenness) would meaningfully improve fan-in/out coverage.

5. **IsolationForest contamination.**  The 10 % contamination prior is arbitrary.
   In production this must be calibrated against the SAR filing budget and
   investigative capacity.

6. **LightGBM data leakage risk.**  `prob_all` scores are computed on the
   training set for visualization.  Production scores must always be on
   held-out or time-ordered data.

7. **No temporal split.**  A realistic evaluation would use a time-based split
   (e.g., train on months 1–6, evaluate on month 7) to respect the
   causality of AML monitoring.

---

## 6. Monitoring Plan

| Metric | Frequency | Alert Threshold | Action |
|--------|-----------|-----------------|--------|
| Daily alert volume | Daily | ±20 % from 30-day rolling average | Ops triage |
| FPR (via quarterly SAR back-test) | Quarterly | > 15 % | Threshold re-calibration |
| Typology coverage (red-team injection) | Semi-annual | < 60 % any typology | Rule + model refit |
| Population Stability Index (PSI) on features | Monthly | PSI > 0.25 | Model re-training |
| Investigator escalation rate | Weekly | < 5 % escalation | Alert tuning |
| LightGBM AUC drift | Monthly | Δ AUC > 0.05 from baseline | Re-training gate |

---

## 7. Model Risk Considerations

- **Overfitting risk (LightGBM):** Trained on synthetic typologies; champion-challenger
  testing on live data for ≥ 6 months is required before production deployment.

- **Adverse action disclosure:** Flagged accounts receive enhanced due diligence,
  not automatic account closure.  Manual investigator review is mandatory.

- **Fairness / disparate impact:** Features must be tested for disparate impact
  across protected classes (geography as race proxy, etc.) under ECOA and
  fair-lending guidance before any customer-facing use.

- **Explainability:** SHAP values must be computed per alert for investigator
  support.  No opaque alerts without a supporting narrative.

- **Model governance alignment:** SR 11-7 / OCC 2011-12 compliance required.
  Annual independent validation.  All three tiers documented in Model Inventory.

- **Data privacy:** Transaction data requires PII controls (pseudonymisation,
  access logging) under GLBA and applicable state privacy laws.

---

*End of memo.  Contact Model Risk Management for independent validation scheduling.*
"""
    return memo
