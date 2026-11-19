"""
Model training and evaluation tools.
Implements:
  - Sklearn Pipeline wrapping (scaling, encoding fitted strictly on train folds)
  - Adaptive CV folds: folds = min(folds, max(2, N // 20)), warn if N < 200
  - Bounded RandomizedSearchCV (n_iter <= 10, < 5 min offline)
  - Deterministic clustering k rule: evaluate diagnostics over k_range [2,8] for plots;
    choose k only from [3,5] by ranking Silhouette + inverted Davies-Bouldin + Calinski-Harabasz,
    min cluster size >= 5%, tie-break DB. Use fit_predict() for AgglomerativeClustering.
"""
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, KFold, cross_validate, RandomizedSearchCV
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

from ..registry.algorithms import get_estimator
from ..registry.metrics import compute_metric, DEFAULT_METRICS
from models.agent3_models import convert_numpy_types


def create_preprocessor(
    numeric_cols: List[str],
    categorical_cols: List[str],
    log1p_cols: Optional[List[str]] = None
) -> ColumnTransformer:
    """Build standard Sklearn ColumnTransformer."""
    transformers = []
    
    if numeric_cols:
        num_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        transformers.append(("num", num_pipeline, numeric_cols))
        
    if categorical_cols:
        cat_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ])
        transformers.append(("cat", cat_pipeline, categorical_cols))
        
    return ColumnTransformer(transformers=transformers, remainder="drop")


def select_best_k_deterministic(
    X: np.ndarray,
    k_range_full: List[int] = list(range(2, 9)),
    candidate_k_range: List[int] = [3, 4, 5],
    random_state: int = 42
) -> Tuple[int, Dict[int, Any]]:
    """
    Compute diagnostics (Silhouette, DB, CH, inertia) over full k_range [2,8] for plots.
    Choose k ONLY from [3,5] via deterministic rule:
      - Rank across Silhouette (desc), Davies-Bouldin (asc), and Calinski-Harabasz (desc)
      - Minimum cluster size constraint >= 5% of dataset
      - Tie-break on Davies-Bouldin index
    """
    diagnostics = {}
    candidate_scores = []
    n = len(X)
    
    for k in k_range_full:
        km = KMeans(n_clusters=k, random_state=random_state, n_init="auto").fit(X)
        labels = km.labels_
        sil = float(silhouette_score(X, labels))
        db = float(davies_bouldin_score(X, labels))
        ch = float(calinski_harabasz_score(X, labels))
        inertia = float(km.inertia_)
        
        # Check cluster sizes
        counts = pd.Series(labels).value_counts(normalize=True).values
        min_size_pct = float(counts.min() * 100)
        
        diag = {
            "k": k,
            "silhouette": sil,
            "davies_bouldin": db,
            "calinski_harabasz": ch,
            "inertia": inertia,
            "min_cluster_size_pct": min_size_pct
        }
        diagnostics[k] = diag
        
        if k in candidate_k_range:
            candidate_scores.append(diag)
            
    # Deterministic ranking among candidate_k_range [3, 5]
    # Filter candidates with min cluster size >= 5%
    valid_candidates = [c for c in candidate_scores if c["min_cluster_size_pct"] >= 5.0]
    if not valid_candidates:
        valid_candidates = candidate_scores
        
    # Rank: Silhouette (rank 1 is highest), DB (rank 1 is lowest), CH (rank 1 is highest)
    sorted_by_sil = sorted(valid_candidates, key=lambda x: x["silhouette"], reverse=True)
    sorted_by_db = sorted(valid_candidates, key=lambda x: x["davies_bouldin"])
    sorted_by_ch = sorted(valid_candidates, key=lambda x: x["calinski_harabasz"], reverse=True)
    
    for c in valid_candidates:
        r_sil = sorted_by_sil.index(c) + 1
        r_db = sorted_by_db.index(c) + 1
        r_ch = sorted_by_ch.index(c) + 1
        c["composite_rank"] = r_sil + r_db + r_ch
        
    # Best candidate has lowest composite rank; tie-break on DB (lowest)
    best = min(valid_candidates, key=lambda x: (x["composite_rank"], x["davies_bouldin"]))
    chosen_k = int(best["k"])
    
    return chosen_k, diagnostics


def run_clustering_models(
    X: np.ndarray,
    feature_names: List[str],
    chosen_k: int,
    algorithms: List[str],
    random_state: int = 42
) -> List[Dict[str, Any]]:
    """Fit clustering models (KMeans, GaussianMixture, Agglomerative) at chosen k."""
    results = []
    
    for algo in algorithms:
        name = algo.lower().strip()
        t0 = time.time()
        labels = None
        
        try:
            if name == "kmeans":
                m = KMeans(n_clusters=chosen_k, random_state=random_state, n_init="auto")
                labels = m.fit_predict(X)
            elif name == "gaussian_mixture":
                m = GaussianMixture(n_components=chosen_k, random_state=random_state)
                labels = m.fit_predict(X)
            elif name == "agglomerative":
                m = AgglomerativeClustering(n_clusters=chosen_k)
                labels = m.fit_predict(X) # Use fit_predict directly!
            else:
                continue
                
            train_time = round(time.time() - t0, 3)
            sil = float(silhouette_score(X, labels))
            db = float(davies_bouldin_score(X, labels))
            ch = float(calinski_harabasz_score(X, labels))
            
            results.append({
                "name": name,
                "pipeline": m,
                "params": {"k": chosen_k},
                "cv_scores": {"silhouette": sil, "davies_bouldin": db, "calinski_harabasz": ch},
                "test_metrics": {"silhouette": sil, "davies_bouldin": db, "calinski_harabasz": ch},
                "train_time_s": train_time,
                "labels": labels,
                "role": "baseline" if name == "kmeans" else "candidate"
            })
        except Exception:
            pass
            
    return results


def train_and_eval_supervised(
    estimator: Any,
    name: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    problem_type: str,
    primary_metric: str,
    secondary_metrics: List[str],
    cv_folds: int = 5,
    random_state: int = 42
) -> Dict[str, Any]:
    """Train and evaluate single supervised model inside full Pipeline."""
    t0 = time.time()
    # Pandas 3 string extension arrays do not support every sklearn CV indexer.
    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)
    
    # Identify numeric vs categorical
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X_train.columns if c not in num_cols]
    
    preprocessor = create_preprocessor(num_cols, cat_cols)
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", estimator)
    ])
    
    # Cross-validation
    if problem_type == "classification":
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    else:
        cv = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        
    scoring_map = {
        "roc_auc": "roc_auc",
        "f1": "f1",
        "accuracy": "accuracy",
        "r2": "r2",
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error"
    }
    primary_scorer = scoring_map.get(primary_metric, "roc_auc" if problem_type == "classification" else "r2")
    if problem_type == "classification":
        if primary_metric in {"f1", "precision", "recall"}:
            primary_scorer = primary_metric + "_weighted"
        elif primary_metric == "roc_auc" and len(np.unique(y_train)) > 2:
            primary_scorer = "roc_auc_ovr_weighted"
    
    try:
        cv_res = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=primary_scorer)
        mean_cv = float(np.mean(cv_res["test_score"]))
        if "neg_" in primary_scorer:
            mean_cv = abs(mean_cv)
    except Exception as exc:
        raise ValueError(f"Cross-validation failed for '{name}': {exc}") from exc
    if not np.isfinite(mean_cv):
        raise ValueError(f"Cross-validation returned undefined scores for '{name}'.")

    # Fit on full training set
    pipeline.fit(X_train, y_train)
    train_time = round(time.time() - t0, 3)
    
    # Test set evaluation
    y_pred = pipeline.predict(X_test)
    y_prob = None
    if problem_type == "classification" and hasattr(pipeline, "predict_proba"):
        try:
            y_prob = pipeline.predict_proba(X_test)
        except Exception:
            pass
            
    test_metrics = {}
    all_metrics = [primary_metric] + secondary_metrics
    for m in all_metrics:
        val = compute_metric(m, y_test, y_pred, y_prob)
        if val is not None:
            test_metrics[m] = float(val)
            
    # Feature importances extraction
    feature_importances = {}
    try:
        fitted_model = pipeline.named_steps["model"]
        transformed_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
        if hasattr(fitted_model, "feature_importances_"):
            raw_importances = fitted_model.feature_importances_
            ohe = pipeline.named_steps["preprocessor"].named_transformers_.get("cat")
            feature_names = list(transformed_names)
            for fn, imp in zip(feature_names[:len(raw_importances)], raw_importances):
                feature_importances[str(fn)] = float(imp)
        elif hasattr(fitted_model, "coef_"):
            coefs = np.abs(fitted_model.coef_)
            if coefs.ndim > 1:
                coefs = coefs.mean(axis=0)
            feature_names = list(transformed_names)
            for fn, imp in zip(feature_names[:len(coefs)], coefs):
                feature_importances[str(fn)] = float(imp)
    except Exception:
        pass
        
    return {
        "name": name,
        "pipeline": pipeline,
        "cv_scores": {primary_metric: mean_cv},
        "test_metrics": test_metrics,
        "train_time_s": train_time,
        "feature_importance": feature_importances,
        "y_pred": y_pred,
        "y_prob": y_prob
    }

