"""
Visualization generators for Agent 3.
STRICT REQUIREMENT: Matplotlib and Seaborn ONLY. No Plotly or Kaleido.
Generates clean PNG figures saved directly into outputs/<run_id>/figures/.
"""
from pathlib import Path
from typing import Any, Dict, List, Optional
import matplotlib
matplotlib.use("Agg") # Non-interactive headless backend
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd


def set_plot_style():
    """Apply consistent publication-grade styling."""
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.titlesize"] = 12
    plt.rcParams["axes.labelsize"] = 10
    plt.rcParams["figure.dpi"] = 150


def save_correlation_heatmap(df: pd.DataFrame, num_cols: List[str], out_path: Path) -> str:
    """Save correlation heatmap PNG."""
    set_plot_style()
    valid_cols = [c for c in num_cols if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if len(valid_cols) < 2:
        return ""
    
    corr = df[valid_cols].corr()
    fig, ax = plt.subplots(figsize=(max(6, len(valid_cols)), max(5, len(valid_cols) - 1)))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", cbar=True, ax=ax, square=True)
    ax.set_title("Correlation Heatmap")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    return str(out_path)


def save_feature_importance_bar(importances: Dict[str, float], out_path: Path, title: str = "Top Feature Importances") -> str:
    """Save horizontal bar chart of top feature importances."""
    set_plot_style()
    if not importances:
        return ""
        
    sorted_imp = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:10]
    names = [x[0] for x in sorted_imp][::-1]
    vals = [x[1] for x in sorted_imp][::-1]
    
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(names, vals, color="steelblue")
    ax.set_title(title)
    ax.set_xlabel("Relative Importance")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    return str(out_path)


def save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, out_path: Path) -> str:
    """Save confusion matrix PNG."""
    set_plot_style()
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    return str(out_path)


def save_residuals_plot(y_true: np.ndarray, y_pred: np.ndarray, out_path: Path) -> str:
    """Save regression residuals plot PNG."""
    set_plot_style()
    residuals = y_true - y_pred
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(y_pred, residuals, alpha=0.6, color="purple", edgecolors="none")
    ax.axhline(0, color="red", linestyle="--", linewidth=1.5)
    ax.set_title("Residuals vs. Predicted Values")
    ax.set_xlabel("Predicted Values")
    ax.set_ylabel("Residuals")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    return str(out_path)


def save_clustering_elbow_silhouette(diagnostics: Dict[int, Dict[str, Any]], out_path: Path) -> str:
    """Save dual elbow and silhouette curve across k PNG."""
    set_plot_style()
    ks = sorted(diagnostics.keys())
    sils = [diagnostics[k]["silhouette"] for k in ks]
    inertias = [diagnostics[k]["inertia"] for k in ks]
    
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax2 = ax1.twinx()
    
    ax1.plot(ks, inertias, "b-o", label="Inertia (Elbow)")
    ax2.plot(ks, sils, "g-s", label="Silhouette Score")
    
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("Inertia", color="b")
    ax2.set_ylabel("Silhouette Score", color="g")
    plt.title("Cluster Evaluation: Elbow and Silhouette across k")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    return str(out_path)


def save_forecast_plot(y_train: np.ndarray, y_test: np.ndarray, y_pred: np.ndarray, out_path: Path) -> str:
    """Save time series actual vs forecast plot PNG."""
    set_plot_style()
    fig, ax = plt.subplots(figsize=(10, 5))
    train_idx = np.arange(len(y_train))
    test_idx = np.arange(len(y_train), len(y_train) + len(y_test))
    
    # Plot recent train (e.g. last 180 days)
    plot_train_start = max(0, len(y_train) - 180)
    ax.plot(train_idx[plot_train_start:], y_train[plot_train_start:], label="Historical Train", color="black", alpha=0.7)
    ax.plot(test_idx, y_test, label="Actual Holdout", color="blue")
    ax.plot(test_idx, y_pred, label="Model Forecast", color="red", linestyle="--")
    
    ax.set_title("90-Day Holdout Demand Forecast vs Actual")
    ax.set_xlabel("Time Step (Days)")
    ax.set_ylabel("Daily Units")
    ax.legend(loc="upper left")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    return str(out_path)

