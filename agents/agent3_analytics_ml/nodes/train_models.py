"""
Node 6: train_models.
Executes training loop over requested algorithms with fault tolerance.
Clustering: diagnostic evaluation over [2,8], selects k from [3,5].
Time series: recursive multi-step forecasting with lag features and SARIMAX.
"""
from typing import Any, Dict, List
import numpy as np
import pandas as pd
from core.agent3_state import Agent3State
from ..registry.algorithms import get_estimator
from ..tools.modeling import (
    train_and_eval_supervised,
    select_best_k_deterministic,
    run_clustering_models
)
from ..tools.time_series import run_time_series_forecasts


def train_models_node(state: Agent3State) -> Dict[str, Any]:
    """Train baseline and candidate models."""
    a1 = state["parsed_a1"]
    a2 = state["parsed_a2"]
    train_df = state["train_df"]
    test_df = state["test_df"]
    features = state["features"]
    target_col = state.get("target_column")
    problem_type = a1.problem_type
    random_state = a2.evaluation_metrics.random_state or 42
    if not a2.ml_algorithms or problem_type == "descriptive" or state.get("errors"):
        return {"model_records": [], "predictions_payload": {}}
    
    # Adaptive CV folds
    n = len(train_df)
    requested_folds = a2.evaluation_metrics.cv.folds if a2.evaluation_metrics.cv else 5
    cv_folds = min(requested_folds, max(2, n // 20), n)
    if problem_type == "classification":
        cv_folds = min(cv_folds, int(train_df[target_col].value_counts().min()))
    if problem_type in {"classification", "regression"} and cv_folds < 2:
        raise ValueError("Not enough training observations per class for cross-validation.")
    
    models: List[Dict[str, Any]] = []
    predictions_payload: Dict[str, Any] = {}
    statistical_results = list(state.get("statistical_results", []))
    warnings = list(state.get("warnings", []))
    
    # 1. Clustering Scenario
    if problem_type == "clustering":
        from ..tools.modeling import create_preprocessor
        from sklearn.pipeline import Pipeline
        num_features = [c for c in features if pd.api.types.is_numeric_dtype(train_df[c])]
        cat_features = [c for c in features if c not in num_features]
        preprocessor = create_preprocessor(num_features, cat_features)
        X = preprocessor.fit_transform(train_df[features])
        if len(X) < 3:
            raise ValueError("Clustering needs at least three observations.")
        
        # Evaluate k_range [2, 8] for plots, choose k in [3, 5]
        chosen_k, diagnostics = select_best_k_deterministic(
            X,
            k_range_full=list(range(2, min(9, len(X)))),
            candidate_k_range=list(range(3 if not state.get("source_plan") else 2, min(6, len(X)))),
            random_state=random_state
        )
        requested_k = set()
        for candidate in (state.get("source_plan") or {}).get("candidate_algorithms", []):
            params = candidate.get("important_parameters", {})
            if set(params) - {"n_clusters", "n_components"}:
                raise NotImplementedError("Clustering currently accepts n_clusters/n_components parameters only.")
            value = params.get("n_clusters", params.get("n_components"))
            if value is not None:
                requested_k.add(int(value))
        if len(requested_k) > 1:
            raise ValueError("Clustering candidates must share the same requested cluster count.")
        if requested_k:
            chosen_k = requested_k.pop()
            if not 2 <= chosen_k < len(X):
                raise ValueError("Cluster count must be between two and the number of observations minus one.")
        
        algos = [m.name for m in a2.ml_algorithms]
        clustering_results = run_clustering_models(X, num_features, chosen_k, algos, random_state)
        for model in clustering_results:
            model["pipeline"] = Pipeline([("preprocessor", preprocessor), ("model", model["pipeline"])])
            predictions_payload[model["name"]] = model["labels"]
        models.extend(clustering_results)
        if clustering_results:
            from ..tools.stats import execute_technique
            labeled = train_df.copy()
            labeled["cluster"] = clustering_results[0]["labels"]
            for technique in a2.statistical_techniques:
                if "cluster" in technique.variables:
                    statistical_results.append(execute_technique(labeled, technique.model_dump()))
        
        # Store diagnostics for visualization
        state["eda_results"]["clustering_diagnostics"] = diagnostics
        state["eda_results"]["chosen_k"] = chosen_k

    # 2. Time Series Scenario
    elif problem_type == "time_series":
        ts_models, ts_preds = run_time_series_forecasts(
            train_df=train_df,
            test_df=test_df,
            target_col=target_col,
            exog_cols=features,
            horizon=len(test_df),
            random_state=random_state,
            algorithms=[m.name for m in a2.ml_algorithms],
            warnings=warnings,
        )
        models.extend(ts_models)
        predictions_payload = ts_preds

    # 3. Supervised Classification & Regression
    else:
        X_train = train_df[features]
        y_train = train_df[target_col].to_numpy()
        X_test = test_df[features]
        y_test = test_df[target_col].to_numpy()
        
        primary_metric = a2.evaluation_metrics.primary
        secondary_metrics = a2.evaluation_metrics.secondary
        
        for ml_algo in a2.ml_algorithms:
            name = ml_algo.name
            candidates = (state.get("source_plan") or {}).get("candidate_algorithms", [])
            from ..agent import canonical_algorithm
            params = next((c.get("important_parameters", {}) for c in candidates
                           if canonical_algorithm(c["name"]) == name), {})
            estimator, warn_msg = get_estimator(name, problem_type, random_state, params)
            if warn_msg:
                warnings.append(warn_msg)
            if estimator is None:
                continue
                
            try:
                res = train_and_eval_supervised(
                    estimator=estimator,
                    name=name,
                    X_train=X_train,
                    y_train=y_train,
                    X_test=X_test,
                    y_test=y_test,
                    problem_type=problem_type,
                    primary_metric=primary_metric,
                    secondary_metrics=secondary_metrics,
                    cv_folds=cv_folds,
                    random_state=random_state
                )
                models.append(res)
                predictions_payload[name] = res["y_pred"]
            except Exception as e:
                warnings.append(f"Model training failed for '{name}': {str(e)}. Continuing run.")

    return {
        "model_records": models,
        "predictions_payload": predictions_payload,
        "statistical_results": statistical_results,
        "warnings": warnings
    }

