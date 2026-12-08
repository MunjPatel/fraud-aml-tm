"""
Visualisation helpers using the shared portfolio plot theme.

Matplotlib figures (for static outputs/PNGs) mirror the shared slate+teal
palette defined in projects/shared/plot_theme.py.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── Palette mirrors shared/plot_theme.py COLORS ──────────────────
_C = {
    "primary":   "#2dd4bf",   # teal
    "secondary": "#38bdf8",   # blue
    "danger":    "#f87171",   # red
    "good":      "#34d399",   # green
    "warn":      "#f59e0b",   # amber
    "neutral":   "#8b9bb4",   # muted grey
    "bg":        "#0f1419",
    "panel":     "#1a2332",
    "grid":      "#243044",
    "text":      "#e7ecf3",
}


def apply_theme(ax: matplotlib.axes.Axes) -> None:
    ax.set_facecolor(_C["panel"])
    ax.grid(True, color=_C["grid"], linewidth=0.7, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(_C["grid"])
    ax.tick_params(colors=_C["text"], labelsize=9)
    ax.title.set_color(_C["text"])
    ax.title.set_fontsize(12)
    ax.title.set_fontweight("bold")
    ax.xaxis.label.set_color(_C["text"])
    ax.yaxis.label.set_color(_C["text"])


def new_fig(nrows: int = 1, ncols: int = 1, **kwargs):
    fig, axes = plt.subplots(nrows, ncols, **kwargs)
    fig.patch.set_facecolor(_C["bg"])
    ax_list = np.array(axes).flatten() if nrows * ncols > 1 else [axes]
    for ax in ax_list:
        apply_theme(ax)
    return fig, axes


def save_fig(fig: matplotlib.figure.Figure, path: str, dpi: int = 150) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=_C["bg"])
    plt.close(fig)
    print(f"  → saved: {path}")


# ─────────────────────────────────────────────────────────────────
# Plot functions
# ─────────────────────────────────────────────────────────────────

def plot_metrics_comparison(metrics_df: pd.DataFrame, output_dir: str) -> None:
    """Side-by-side bar charts: recall, FPR, prec@budget."""
    fig, axes = new_fig(1, 3, figsize=(15, 5))
    ax1, ax2, ax3 = axes.flatten()

    models  = metrics_df["model"].tolist()
    palette = [_C["warn"], _C["secondary"], _C["primary"]]

    for ax, col, title, ylabel in [
        (ax1, "recall",          "Overall Recall",       "Rate"),
        (ax2, "fpr",             "False Positive Rate",  "Rate"),
        (ax3, "prec_at_budget",  "Precision @ 5% Budget","Precision"),
    ]:
        ax.bar(models, metrics_df[col], color=palette[: len(models)])
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 1.05)
        for i, v in enumerate(metrics_df[col]):
            ax.text(i, v + 0.02, f"{v:.1%}", ha="center",
                    fontsize=9, color=_C["text"])

    fig.suptitle(
        "Model Comparison — AML Detection", color=_C["text"],
        fontsize=14, fontweight="bold"
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig, os.path.join(output_dir, "metrics_comparison.png"))


def plot_typology_coverage(metrics_list: list[dict], output_dir: str) -> None:
    """Annotated heatmap of per-typology recall by model."""
    typologies = ["structuring", "rapid_movement", "fan_in", "fan_out"]
    models     = [m["model"] for m in metrics_list]

    matrix = np.zeros((len(models), len(typologies)))
    for i, m in enumerate(metrics_list):
        for j, typ in enumerate(typologies):
            v = m.get("typology_coverage", {}).get(typ) or 0.0
            matrix[i, j] = v

    fig, ax = new_fig(figsize=(11, 4))
    im = ax.imshow(matrix, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
    ax.set_xticks(range(len(typologies)))
    ax.set_xticklabels(typologies, rotation=20, ha="right", color=_C["text"])
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models, color=_C["text"])

    for i in range(len(models)):
        for j in range(len(typologies)):
            ax.text(j, i, f"{matrix[i, j]:.0%}",
                    ha="center", va="center",
                    color="black", fontsize=11, fontweight="bold")

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Coverage (Recall)", color=_C["text"])
    cbar.ax.yaxis.set_tick_params(color=_C["text"])
    ax.set_title("Typology Coverage by Model")
    save_fig(fig, os.path.join(output_dir, "typology_coverage.png"))


def plot_score_distributions(
    features_df: pd.DataFrame,
    rule_scores: np.ndarray,
    if_scores: np.ndarray,
    lgbm_scores: np.ndarray,
    output_dir: str,
) -> None:
    """Score histograms split by bad / clean."""
    fig, axes = new_fig(1, 3, figsize=(15, 5))
    is_bad = features_df["is_bad"].values.astype(bool)

    for ax, scores, name, color in zip(
        axes.flatten(),
        [rule_scores, if_scores, lgbm_scores],
        ["Rules (sum-score)", "IsolationForest", "LightGBM"],
        [_C["warn"], _C["secondary"], _C["primary"]],
    ):
        ax.hist(
            scores[~is_bad], bins=30, alpha=0.55,
            color=_C["neutral"], label="Clean", density=True
        )
        ax.hist(
            scores[is_bad], bins=30, alpha=0.80,
            color=color, label="Bad Actor", density=True
        )
        ax.set_title(name)
        ax.set_xlabel("Risk Score")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8, labelcolor=_C["text"],
                  facecolor=_C["panel"], edgecolor=_C["grid"])

    fig.suptitle(
        "Risk Score Distributions — Bad vs Clean",
        color=_C["text"], fontsize=13, fontweight="bold"
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig, os.path.join(output_dir, "score_distributions.png"))


def plot_feature_importance(importance_dict: dict, output_dir: str) -> None:
    """Horizontal bar chart of LightGBM split-gain feature importances."""
    items    = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
    features = [i[0] for i in items]
    values   = [i[1] for i in items]

    fig, ax = new_fig(figsize=(10, 6))
    ax.barh(range(len(features)), values, color=_C["primary"])
    ax.set_yticks(range(len(features)))
    ax.set_yticklabels(features, color=_C["text"])
    ax.invert_yaxis()
    ax.set_xlabel("Feature Importance (split gain)")
    ax.set_title("LightGBM Feature Importance")
    fig.tight_layout()
    save_fig(fig, os.path.join(output_dir, "feature_importance.png"))


def plot_precision_recall_curves(
    features_df: pd.DataFrame,
    if_scores: np.ndarray,
    lgbm_scores: np.ndarray,
    output_dir: str,
) -> None:
    """Precision-recall curves for IF and LGBM."""
    from sklearn.metrics import auc, precision_recall_curve

    y_true = features_df["is_bad"].values
    fig, ax = new_fig(figsize=(8, 6))

    for scores, name, color in [
        (if_scores,   "IsolationForest", _C["secondary"]),
        (lgbm_scores, "LightGBM",        _C["primary"]),
    ]:
        p, r, _ = precision_recall_curve(y_true, scores)
        pr_auc  = auc(r, p)
        ax.plot(r, p, color=color, label=f"{name} (AUC={pr_auc:.3f})", linewidth=2)

    # Random baseline
    base = float(y_true.mean())
    ax.axhline(
        base, color=_C["neutral"], linestyle="--",
        linewidth=1, label=f"Random ({base:.3f})"
    )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=9, labelcolor=_C["text"],
              facecolor=_C["panel"], edgecolor=_C["grid"])
    save_fig(fig, os.path.join(output_dir, "precision_recall_curves.png"))


def plot_alerts_per_tp(metrics_df: pd.DataFrame, output_dir: str) -> None:
    """Bar chart: alerts per true positive (investigator productivity proxy)."""
    models = metrics_df["model"].tolist()
    vals   = metrics_df["alerts_per_tp"].tolist()
    palette = [_C["warn"], _C["secondary"], _C["primary"]]

    fig, ax = new_fig(figsize=(8, 5))
    ax.bar(models, vals, color=palette[: len(models)])
    ax.set_title("Alerts per True Positive (lower = better)")
    ax.set_ylabel("Alerts / TP  (Investigator Work-per-Hit)")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.1, f"{v:.1f}", ha="center",
                fontsize=10, color=_C["text"])
    fig.tight_layout()
    save_fig(fig, os.path.join(output_dir, "alerts_per_tp.png"))
