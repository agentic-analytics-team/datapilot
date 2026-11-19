"""Shared executable parameter contracts for the planner and local executor."""
import re


def imputation_strategy(value: str) -> str:
    value = str(value).strip().lower()
    parts = {p.strip() for p in re.split(r"[,;+]", value) if p.strip()}
    if parts == {"mode_for_categorical", "median_for_numeric"}:
        return "median_for_numeric_mode_for_categorical"
    allowed = {"median_for_numeric_mode_for_categorical", "median_for_numeric", "median_for_numerical",
               "mean_for_numeric", "mean_for_numerical", "mode_for_categorical", "most_frequent_for_categorical",
               "median", "mean", "mode", "most_frequent", "constant", "fill", "drop", "drop_rows"}
    if value not in allowed:
        raise ValueError(f"Unsupported imputation strategy: {value}")
    return value


def validate_execution_contracts(plan):
    if plan.status == "ready" and not plan.analysis_steps:
        raise ValueError("A ready plan must contain an executable analysis step.")
    preprocess_ids = {s.step_id for s in plan.preprocessing_steps}
    for step in plan.preprocessing_steps:
        if step.operation == "handle_missing_values":
            step.parameters["strategy"] = imputation_strategy(step.parameters.get("strategy", "median_for_numeric_mode_for_categorical"))
    for step in plan.analysis_steps:
        refs = preprocess_ids.intersection(step.inputs)
        if refs:
            raise ValueError(f"Step {step.step_id}: preprocessing references {sorted(refs)} belong in depends_on, not inputs. Use exact dataset columns in inputs.")
        params = step.parameters
        if step.action in {"group_aggregation", "segmentation_analysis"}:
            spec = params.get("aggregations", params.get("aggregation", params.get("agg", "sum")))
            functions = [v for val in spec.values() for v in (val if isinstance(val, list) else [val])] if isinstance(spec, dict) else [spec]
            if any(not isinstance(f,str) or f not in {"sum", "mean", "median", "min", "max", "std", "count", "size", "nunique"} for f in functions):
                raise ValueError(f"Step {step.step_id}: unsupported aggregation function.")
        if step.action == "correlation_analysis" and params.get("method", "pearson").lower() not in {"pearson", "spearman", "kendall"}:
            raise ValueError(f"Step {step.step_id}: unsupported correlation method.")
    return plan
