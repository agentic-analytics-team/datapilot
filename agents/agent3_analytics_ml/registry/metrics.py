"""
Canonical metric registry and scoring utilities.
Supported metrics:
  - Classification: accuracy, precision, recall, f1, roc_auc, pr_auc
  - Regression: rmse, mae, r2, mape, smape
  - Clustering: silhouette, davies_bouldin, calinski_harabasz
"""
import difflib
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
from sklearn.utils.multiclass import unique_labels
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    mean_squared_error, mean_absolute_error, r2_score,
    mean_absolute_percentage_error,
    silhouette_score, davies_bouldin_score, calinski_harabasz_score
)

CANONICAL_METRICS = [
    "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
    "rmse", "mae", "r2", "mape", "smape",
    "silhouette", "davies_bouldin", "calinski_harabasz"
]

DEFAULT_METRICS = {
    "classification": ("roc_auc", ["f1", "precision", "recall", "accuracy"]),
    "regression": ("r2", ["rmse", "mae"]),
    "clustering": ("silhouette", ["davies_bouldin", "calinski_harabasz"]),
    "time_series": ("mape", ["rmse", "mae", "smape"])
}

def smape_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Symmetric Mean Absolute Percentage Error."""
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    diff = np.abs(y_true - y_pred)
    # Avoid zero division
    valid = denom > 1e-8
    if not np.any(valid):
        return 0.0
    return float(np.mean(diff[valid] / denom[valid]))


def compute_metric(name: str, y_true: Any, y_pred: Any, y_prob: Optional[Any] = None) -> Optional[float]:
    """Compute single metric given predictions."""
    metric = name.lower().strip()
    try:
        y_t = np.asarray(y_true)
        y_p = np.asarray(y_pred)
        labels = unique_labels(y_t, y_p) if metric in {"precision", "recall", "f1", "roc_auc", "pr_auc"} else []
        average = "binary" if len(labels) == 2 else "weighted"
        kwargs = {"pos_label": labels[-1]} if len(labels) == 2 else {}
        
        if metric == "accuracy":
            return float(accuracy_score(y_t, y_p))
        elif metric == "precision":
            return float(precision_score(y_t, y_p, average=average, zero_division=0, **kwargs))
        elif metric == "recall":
            return float(recall_score(y_t, y_p, average=average, zero_division=0, **kwargs))
        elif metric == "f1":
            return float(f1_score(y_t, y_p, average=average, zero_division=0, **kwargs))
        elif metric == "roc_auc":
            if y_prob is not None:
                if len(labels) > 2:
                    return float(roc_auc_score(y_t, y_prob, multi_class="ovr", average="weighted", labels=labels))
                scores = y_prob[:, 1] if getattr(y_prob, "ndim", 1) == 2 else y_prob
                return float(roc_auc_score(y_t, scores))
            return float(roc_auc_score(y_t, y_p))
        elif metric == "pr_auc":
            if y_prob is not None:
                if len(labels) > 2:
                    return float(average_precision_score(label_binarize(y_t, classes=labels), y_prob, average="weighted"))
                scores = y_prob[:, 1] if getattr(y_prob, "ndim", 1) == 2 else y_prob
                return float(average_precision_score(y_t, scores, pos_label=labels[-1]))
            return float(average_precision_score(y_t, y_p))
        elif metric == "rmse":
            return float(np.sqrt(mean_squared_error(y_t, y_p)))
        elif metric == "mae":
            return float(mean_absolute_error(y_t, y_p))
        elif metric == "r2":
            return float(r2_score(y_t, y_p))
        elif metric == "mape":
            return float(mean_absolute_percentage_error(y_t, y_p))
        elif metric == "smape":
            return float(smape_score(y_t, y_p))
    except Exception:
        return None
    return None

