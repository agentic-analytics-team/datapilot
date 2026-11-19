"""
Node 2: load_and_finalize_data.
Loads dataset, screens features, executes unapplied preprocessing, partitions data.
Adaptive CV folds: folds = min(folds, max(2, N // 20)), always warn when N < 200.
"""
from pathlib import Path
from typing import Any, Dict, List
import pandas as pd
from sklearn.model_selection import train_test_split
from core.agent3_state import Agent3State
from ..tools.leakage import screen_features


def load_and_finalize_node(state: Agent3State) -> Dict[str, Any]:
    """Load dataset, screen features, and partition into train/test."""
    a1 = state["parsed_a1"]
    a2 = state["parsed_a2"]
    warnings = list(state.get("warnings", []))
    
    dataset_path = state.get("structured_dataset_path") or (state.get("user_input", {}).get("dataset_path"))
    if isinstance(state.get("input_df"), pd.DataFrame):
        df = state["input_df"].copy(deep=True)
    else:
        from agents.agent1_business_data.profiler import load_dataset
        df = load_dataset(dataset_path)
    n = len(df)
    forecast_config = state.get('forecast_config') or {}
    if forecast_config and not state.get('errors'):
        from ..tools.forecasting import prepare_sales_series
        df, notes = prepare_sales_series(df, a2.evaluation_metrics.time_column, a1.target_variable, forecast_config)
        warnings.extend(notes)
        n = len(df)
    
    # Check tiny dataset warning
    if n < 200:
        warnings.append(f"Small dataset detected (N={n} < 200). Statistical estimates may have higher variance.")

    # Check for unsupported evaluation metrics
    from ..registry.metrics import CANONICAL_METRICS
    prim_m = a2.evaluation_metrics.primary
    if a2.ml_algorithms and prim_m not in CANONICAL_METRICS:
        raise ValueError(f"Unsupported primary metric '{prim_m}'. Revise evaluation_strategy.metrics.")
    for sec_m in a2.evaluation_metrics.secondary:
        if sec_m not in CANONICAL_METRICS:
            warnings.append(f"Unsupported secondary metric '{sec_m}' dropped with warning.")

    # Check for unsupported plan steps
    valid_step_types = {"eda", "statistical_test", "preprocessing", "model_training", "evaluation", "visualization"}
    for step in ([] if state.get("source_plan") else a2.analysis_plan):
        if step.type not in valid_step_types:
            warnings.append(f"Unsupported plan step '{step.id}' (type '{step.type}') skipped with warning.")
        
    # Feature screening (all-NaN, ID-like, target leakage)
    target_var = a1.target_variable
    relevant_feats = list(a1.relevant_features)
    for step in (state.get("source_plan") or {}).get("preprocessing_steps", []):
        if step["operation"] == "select_features":
            relevant_feats = step.get("parameters", {}).get("features", step.get("columns", relevant_feats))
    
    missing = [c for c in relevant_feats if c not in df.columns]
    if missing and not state.get("errors"):
        raise ValueError(f"Planned feature columns are missing after preprocessing: {missing}")
    cleaned_features = [c for c in relevant_feats if c in df.columns and c != target_var]
    
    # Train / Test splitting strategy
    split_cfg = a2.evaluation_metrics.split
    strategy = split_cfg.strategy if split_cfg else "standard"
    random_state = a2.evaluation_metrics.random_state or 42
    
    train_df = df
    test_df = df
    
    modeling = bool(a2.ml_algorithms) and not state.get("errors")
    if not modeling:
        strategy = "none"
    if modeling and target_var:
        if target_var not in df:
            raise ValueError(f"Target '{target_var}' is missing after preprocessing.")
        dropped = int(df[target_var].isna().sum())
        if dropped:
            warnings.append(f"Dropped {dropped} rows with missing target values before splitting.")
            df = df.dropna(subset=[target_var]).copy()
        if a1.problem_type == "classification" and df[target_var].nunique() < 2:
            raise ValueError("Classification needs at least two target classes.")
    if strategy == "stratified" and target_var and target_var in df.columns:
        test_size = split_cfg.test_size if split_cfg and split_cfg.test_size else 0.2
        train_df, test_df = train_test_split(
            df,
            test_size=test_size,
            stratify=df[target_var],
            random_state=random_state
        )
    elif strategy == "temporal":
        time_column = a2.evaluation_metrics.time_column
        if not time_column or time_column not in df:
            raise ValueError("Forecasting requires a valid time_column.")
        df[time_column] = pd.to_datetime(df[time_column], errors="raise")
        df = df.sort_values(time_column).reset_index(drop=True)
        if df[time_column].isna().any() or df[time_column].duplicated().any():
            raise ValueError("Forecasting requires unique, nonmissing timestamps; aggregate duplicate timestamps first.")
        if len(df) < 3 or pd.infer_freq(df[time_column]) is None:
            raise ValueError("Forecasting requires regularly spaced timestamps; fill date gaps first.")
        horizon = max(1, int(len(df)*0.2)) if forecast_config else (split_cfg.test_horizon_days if split_cfg and split_cfg.test_horizon_days else max(1, int(len(df)*0.2)))
        if not 0 < horizon < len(df):
            raise ValueError("Forecast holdout size must be smaller than the dataset.")
        train_df = df.iloc[:-horizon].copy()
        test_df = df.iloc[-horizon:].copy()
        if a1.problem_type == 'time_series' and (test_df[target_var] == 0).any() and a2.evaluation_metrics.primary == 'mape':
            a2 = a2.model_copy(deep=True)
            a2.evaluation_metrics.primary = 'mae'
            warnings.append('The requested MAPE ranking is unsuitable for zero-sales periods; models are ranked by MAE instead.')
    elif strategy == "none":
        # Clustering scenario
        train_df = df
        test_df = df
    else:
        # Standard regression split
        test_size = split_cfg.test_size if split_cfg and split_cfg.test_size else 0.2
        train_df, test_df = train_test_split(
            df,
            test_size=test_size,
            random_state=random_state
        )

    if modeling:
        # Screening uses training data only; holdout outcomes never select features.
        cleaned_features, screen_warns = screen_features(
            df=train_df, features=cleaned_features, target_col=target_var,
            problem_type=a1.problem_type, random_state=random_state,
        )
        warnings.extend(screen_warns)
        if not cleaned_features and a1.problem_type != "time_series":
            raise ValueError("No usable model features remain after screening.")
    return {
        "df": df,
        "train_df": train_df,
        "test_df": test_df,
        "features": cleaned_features,
        "target_column": target_var,
        "time_column": a2.evaluation_metrics.time_column,
        "warnings": warnings,
        "parsed_a2": a2,
    }
