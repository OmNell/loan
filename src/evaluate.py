from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score, log_loss,
    precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve,
)


def calculate_metrics(y_true: pd.Series | np.ndarray, probabilities: np.ndarray) -> tuple[dict[str, float | list[list[int]]], float]:
    """计算排序、概率和阈值类指标，以及验证集最佳 F1 阈值。"""
    y = np.asarray(y_true)
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-7, 1 - 1e-7)
    fpr, tpr, _ = roc_curve(y, p)
    precision_curve, recall_curve, thresholds = precision_recall_curve(y, p)
    if len(thresholds):
        scores = 2 * precision_curve[:-1] * recall_curve[:-1] / np.maximum(precision_curve[:-1] + recall_curve[:-1], 1e-12)
        threshold = float(thresholds[int(np.nanargmax(scores))])
    else:
        threshold = 0.5
    pred = (p >= 0.5).astype(int)
    metrics: dict[str, float | list[list[int]]] = {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "ks": float(np.max(tpr - fpr)),
        "logloss": float(log_loss(y, p)),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }
    return metrics, threshold


def plot_curves(y_true: np.ndarray, predictions: dict[str, np.ndarray], plot_dir) -> None:
    plot_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, pred in predictions.items():
        fpr, tpr, _ = roc_curve(y_true, pred)
        ax.plot(fpr, tpr, label=f"{name} ({roc_auc_score(y_true, pred):.4f})")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="Validation ROC Curves")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(plot_dir / "roc_curves.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, pred in predictions.items():
        precision, recall, _ = precision_recall_curve(y_true, pred)
        ax.plot(recall, precision, label=f"{name} ({average_precision_score(y_true, pred):.4f})")
    ax.set(xlabel="Recall", ylabel="Precision", title="Validation PR Curves"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(plot_dir / "pr_curves.png", dpi=150); plt.close(fig)


def plot_confusion(name: str, matrix: list[list[int]], plot_dir) -> None:
    fig, ax = plt.subplots(figsize=(5, 4)); image = ax.imshow(matrix, cmap="Blues")
    for i in range(2):
        for j in range(2): ax.text(j, i, str(matrix[i][j]), ha="center", va="center")
    ax.set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicted", ylabel="Actual", title=f"{name} Confusion Matrix")
    fig.colorbar(image, ax=ax); fig.tight_layout(); fig.savefig(plot_dir / f"{name}_confusion_matrix.png", dpi=150); plt.close(fig)


def plot_auc_comparison(metrics: dict[str, dict], plot_dir) -> None:
    names = list(metrics); values = [metrics[n]["roc_auc"] for n in names]
    fig, ax = plt.subplots(figsize=(8, 5)); bars = ax.bar(names, values, color="#4C78A8")
    ax.set_ylim(max(0, min(values) - 0.05), min(1, max(values) + 0.05)); ax.set_ylabel("ROC-AUC"); ax.set_title("Validation AUC Comparison"); ax.tick_params(axis="x", rotation=25)
    for bar, val in zip(bars, values): ax.text(bar.get_x() + bar.get_width()/2, val, f"{val:.4f}", ha="center", va="bottom")
    fig.tight_layout(); fig.savefig(plot_dir / "model_auc_comparison.png", dpi=150); plt.close(fig)


def plot_importance(name: str, importance: pd.Series, plot_dir, top_n: int = 30) -> None:
    top = importance.sort_values(ascending=False).head(top_n).sort_values()
    fig, ax = plt.subplots(figsize=(8, max(5, len(top) * 0.25))); ax.barh(top.index, top.values, color="#59A14F")
    ax.set_title(f"{name} Top {min(top_n, len(top))} Feature Importance"); fig.tight_layout(); fig.savefig(plot_dir / f"{name}_feature_importance.png", dpi=150); plt.close(fig)
