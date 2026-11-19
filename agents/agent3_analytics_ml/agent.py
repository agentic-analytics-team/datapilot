"""Agent 3 entry point, following DataPilot's shared-state node convention."""
from __future__ import annotations

import logging
import re
import uuid

import pandas as pd

from agents.agent1_business_data.profiler import load_dataset
from agents.agent2_analysis_planning.models import AnalysisPlan
from core.state import DataPilotState
from core.agent3_config import settings
from core.forecasting import requested_quarter, validate_forecast_model
from .graph import build_analytics_ml_graph

logger = logging.getLogger(__name__)

PROBLEM_TYPES = {
    "predictive_classification": "classification",
    "predictive_regression": "regression",
    "time_series_forecasting": "time_series",
    "clustering": "clustering",
}


def canonical_algorithm(name: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    for suffix in ("_classifier", "_regressor", "_classification", "_regression"):
        if value.endswith(suffix) and value not in {"logistic_regression", "linear_regression"}:
            value = value[:-len(suffix)]
    return {"k_means": "kmeans", "randomforest": "random_forest",
            "gaussian_mixture_model": "gaussian_mixture", "agglomerative_clustering": "agglomerative",
            "logistic": "logistic_regression"}.get(value, value)


def _build_agent3_input(state: DataPilotState, plan: AnalysisPlan) -> dict:
    """Translate the project's upstream contracts to the private subgraph."""
    dataset = state.get("dataset")
    if not isinstance(dataset, pd.DataFrame):
        dataset = load_dataset(state["file_path"])
    if dataset.empty:
        raise ValueError("Agent 3 requires a non-empty dataset.")
    problem = PROBLEM_TYPES.get(plan.problem_type, "descriptive")
    requested_training = any(s.action.startswith("train_") for s in plan.analysis_steps)
    if requested_training and problem == "descriptive":
        raise ValueError("Model training requires a predictive, clustering or forecasting problem type.")
    training = [s for s in plan.analysis_steps if s.action.startswith("train_")]
    expected_action = {"classification": "train_classifier", "regression": "train_regressor",
                       "clustering": "train_clustering", "time_series": "train_forecasting_model"}.get(problem)
    if len(training) > 1 or any(s.action != expected_action for s in training):
        raise ValueError("Use one training action matching the plan's problem_type; list model candidates in candidate_algorithms.")
    validation = plan.evaluation_strategy.validation_method.lower()
    if problem in {"classification", "regression"} and any(word in validation for word in ["temporal", "chronological", "time series", "time-series"]):
        raise NotImplementedError("Temporal validation is supported by time_series_forecasting plans only.")
    target = plan.target_variable
    features = plan.feature_columns or [c for c in dataset.columns if c != target]
    metrics = plan.evaluation_strategy.metrics
    default_metric = {"classification": "accuracy", "regression": "rmse",
                      "clustering": "silhouette", "time_series": "mape"}.get(problem, "none")
    time_column = (state.get("question_analysis") or {}).get("time_column")
    for step in plan.analysis_steps:
        time_column = step.parameters.get("time_column", step.parameters.get("date_column", time_column))
        if not time_column and step.action in {"trend_analysis", "train_forecasting_model"}:
            time_column = next((c for c in step.inputs if c != target), None)
    if not time_column:
        time_column = next((c for c in dataset if pd.api.types.is_datetime64_any_dtype(dataset[c])), None)
    if not time_column:
        time_column = next((c for c in dataset if "date" in c.lower() or "time" in c.lower()), None)
    forecast_config = {}
    if problem == 'time_series':
        params: dict = next((s.parameters for s in training if s.action == 'train_forecasting_model'), {})
        period = requested_quarter(state.get('business_question', ''))
        if period:
            if params.get('frequency', 'D') not in {'D', 'daily'}:
                raise ValueError('Calendar-quarter forecasts use frequency=D and provide monthly totals from daily forecasts.')
            for key, expected in zip(['forecast_start', 'forecast_end'], period):
                if params.get(key) and str(params[key]) != expected:
                    raise ValueError('The forecast plan dates conflict with the requested calendar quarter.')
            forecast_config = {**params, 'forecast_start': period[0], 'forecast_end': period[1]}
        elif params.get('forecast_start') and params.get('forecast_end'):
            forecast_config = dict(params)
        if forecast_config:
            forecast_config.setdefault('frequency', 'D')
            forecast_config.setdefault('aggregation', 'sum')
            transaction_data = any(c.lower() in {'order_id', 'transaction_id', 'invoice_id'} for c in dataset.columns)
            sales_target = target and any(word in target.lower() for word in ['sale', 'revenue', 'quantity', 'units', 'amount'])
            forecast_config.setdefault('missing_period_policy', 'zero' if transaction_data and sales_target else 'reject')
            features = [time_column] if time_column else []
    split = {"strategy": "stratified" if problem == "classification" else "standard", "test_size": 0.2}
    if problem in {"descriptive", "clustering"}:
        split = {"strategy": "none"}
    if problem == "time_series":
        split = {"strategy": "temporal", "test_horizon_days": max(1, int(len(dataset) * 0.2))}
    for step in plan.preprocessing_steps:
        if step.operation == "split_train_test":
            split.update(step.parameters)
    algorithms = [{"name": canonical_algorithm(a.name), "role": "candidate"}
                  for a in plan.candidate_algorithms]
    if problem == "time_series":
        for algorithm in plan.candidate_algorithms:
            validate_forecast_model(canonical_algorithm(algorithm.name), algorithm.important_parameters)
    if requested_training and not algorithms:
        default = {"classification": "logistic_regression", "regression": "linear_regression",
                   "clustering": "kmeans", "time_series": "seasonal_naive"}[problem]
        algorithms = [{"name": default, "role": "baseline"}]
    folds = 5
    for step in plan.analysis_steps:
        if step.action == "cross_validation":
            folds = int(step.parameters.get("folds", step.parameters.get("n_splits", folds)))
    return {
        "run_id": uuid.uuid4().hex,
        "input_df": dataset.copy(deep=True),
        "source_plan": plan.model_dump(),
        "forecast_config": forecast_config,
        "structured_dataset_path": state.get("file_path", ""),
        "agent1_output": {
            "business_question": state.get("business_question", ""),
            "business_objective": plan.business_objective,
            "problem_type": problem, "target_variable": target,
            "relevant_features": features,
            "data_profile": {
                "rows": len(dataset), "columns": len(dataset.columns),
                "dtypes": {c: str(t) for c, t in dataset.dtypes.items()},
                "numeric_columns": dataset.select_dtypes(include="number").columns.tolist(),
                "categorical_columns": dataset.select_dtypes(exclude="number").columns.tolist(),
            },
        },
        "agent2_output": {
            "analysis_plan": [{"step": i + 1, "id": s.step_id, "type": s.action,
                               "description": s.name, "params": s.parameters}
                              for i, s in enumerate(plan.analysis_steps)],
            "ml_algorithms": algorithms,
            "evaluation_metrics": {"primary": metrics[0].lower() if metrics else default_metric,
                                   "random_state": settings.RANDOM_SEED,
                                   "secondary": [m.lower() for m in metrics[1:]],
                                   "split": split, "time_column": time_column,
                                   "cv": {"strategy": "kfold", "folds": folds}},
        },
        "errors": [], "warnings": [],
    }


def run_agent3(state: DataPilotState) -> dict:
    """Run the private subgraph and expose JSON-safe frontend results."""
    errors = list(state.get("errors") or [])
    raw_plan = state.get("analysis_plan")
    if not raw_plan or errors:
        return {"analysis_results": {"status": "skipped", "warnings": [
            "Agent 3 needs a valid analysis plan and successful upstream agents."]}}
    try:
        plan = AnalysisPlan.model_validate(raw_plan)
        if plan.status != "ready":
            return {"analysis_results": {
                "status": "skipped", "warnings": ["Agent 2's plan is not ready for execution."],
                "clarification_questions": plan.clarification_questions,
            }}
        private_state = _build_agent3_input(state, plan)
        result = build_analytics_ml_graph().invoke(private_state)["analytics_results"]
        return {"analysis_results": result, "run_id": private_state["run_id"],
                "errors": [*errors, *result.get("errors", [])]}
    except Exception as exc:
        logger.exception("Agent 3 execution failed")
        message = f"Agent 3: {type(exc).__name__}: {exc}"
        return {"analysis_results": {"status": "error", "errors": [message]},
                "errors": [*errors, message]}
