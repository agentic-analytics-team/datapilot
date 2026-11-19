"""
Canonical algorithm registry and parameter grids for Agent 3.
Estimators:
  - logistic_regression, linear_regression, ridge, lasso
  - random_forest, gradient_boosting, xgboost, lightgbm
  - kmeans, gaussian_mixture, agglomerative
  - seasonal_naive, holt_winters, sarimax
"""
import difflib
from typing import Any, Dict, List, Optional, Tuple
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor
)
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture

CANONICAL_ALGORITHMS = [
    "logistic_regression", "linear_regression", "ridge", "lasso",
    "random_forest", "gradient_boosting", "xgboost", "lightgbm",
    "kmeans", "gaussian_mixture", "agglomerative", "dbscan",
    "seasonal_naive", "holt_winters", "sarimax"
]

def suggest_closest_algorithm(name: str) -> Optional[str]:
    """Find closest canonical algorithm using difflib."""
    matches = difflib.get_close_matches(name.lower(), CANONICAL_ALGORITHMS, n=1, cutoff=0.5)
    return matches[0] if matches else None


def get_estimator(
    name: str,
    problem_type: str,
    random_state: int = 42,
    params: Optional[Dict[str, Any]] = None
) -> Tuple[Optional[Any], Optional[str]]:
    """
    Instantiate estimator given canonical name and problem type.
    Returns (estimator_instance, warning_or_error_message).
    """
    p = params or {}
    p = {k: v for k, v in p.items() if k != "random_state"}
    algo = name.lower().strip()
    
    if algo not in CANONICAL_ALGORITHMS:
        closest = suggest_closest_algorithm(algo)
        msg = f"Unknown algorithm '{name}' skipped."
        if closest:
            msg += f" Did you mean '{closest}'?"
        return None, msg

    if problem_type == "classification":
        if algo == "logistic_regression":
            return LogisticRegression(**{"random_state": random_state, "max_iter": 1000, "class_weight": "balanced", **p}), None
        elif algo == "random_forest":
            return RandomForestClassifier(**{"random_state": random_state, "class_weight": "balanced", **p}), None
        elif algo == "gradient_boosting":
            return GradientBoostingClassifier(random_state=random_state, **p), None
        elif algo == "xgboost":
            try:
                import xgboost as xgb
            except ImportError:
                return None, "XGBoost is unavailable; install requirements-optional.txt to enable it."
            return xgb.XGBClassifier(random_state=random_state, eval_metric="logloss", **p), None
        elif algo == "lightgbm":
            try:
                import lightgbm as lgb
            except ImportError:
                return None, "LightGBM is unavailable; install requirements-optional.txt to enable it."
            return lgb.LGBMClassifier(random_state=random_state, verbose=-1, **p), None
        else:
            return None, f"Algorithm '{algo}' is not applicable to classification."

    elif problem_type == "regression":
        if algo == "linear_regression":
            return LinearRegression(**p), None
        elif algo == "ridge":
            return Ridge(random_state=random_state, **p), None
        elif algo == "lasso":
            return Lasso(random_state=random_state, **p), None
        elif algo == "random_forest":
            return RandomForestRegressor(random_state=random_state, **p), None
        elif algo == "gradient_boosting":
            return GradientBoostingRegressor(random_state=random_state, **p), None
        elif algo == "xgboost":
            try:
                import xgboost as xgb
            except ImportError:
                return None, "XGBoost is unavailable; install requirements-optional.txt to enable it."
            return xgb.XGBRegressor(random_state=random_state, **p), None
        elif algo == "lightgbm":
            try:
                import lightgbm as lgb
            except ImportError:
                return None, "LightGBM is unavailable; install requirements-optional.txt to enable it."
            return lgb.LGBMRegressor(random_state=random_state, verbose=-1, **p), None
        else:
            return None, f"Algorithm '{algo}' is not applicable to regression."

    elif problem_type == "clustering":
        if algo == "kmeans":
            k = p.get("n_clusters", 4)
            return KMeans(n_clusters=k, random_state=random_state, n_init="auto"), None
        elif algo == "gaussian_mixture":
            k = p.get("n_components", 4)
            return GaussianMixture(n_components=k, random_state=random_state), None
        elif algo == "agglomerative":
            k = p.get("n_clusters", 4)
            return AgglomerativeClustering(n_clusters=k), None
        else:
            return None, f"Algorithm '{algo}' is not applicable to clustering."

    elif problem_type == "time_series":
        # Time-series models handled specifically in time_series tool
        return None, None

    return None, f"Unsupported problem type '{problem_type}'."

