"""Execute the native DataPilot plan in its declared dependency order."""
from ..tools.plan_execution import (MODEL_ACTIONS, GROUP_PARAMETER_KEYS, VALUE_PARAMETER_KEYS,
                                   analyze, preprocess, parameter_columns)


def execute_plan_node(state):
    if not state.get("source_plan"):
        return {}
    plan = state["source_plan"]
    df = state["input_df"].copy(deep=True)
    results, failed, outputs = [], set(), {}
    errors = list(state.get("errors", []))
    statistical = []
    modeling = bool(state["parsed_a2"].ml_algorithms)
    for step in [*plan.get("preprocessing_steps", []), *plan.get("analysis_steps", [])]:
        step_id = step["step_id"]
        action = step.get("operation", step.get("action"))
        record = {"step_id": step_id, "action": action, "name": step.get("name", action)}
        if any(dep in failed for dep in step.get("depends_on", [])):
            failed.add(step_id)
            results.append({**record, "status": "blocked", "error": "A required earlier step failed."})
            continue
        try:
            if action in MODEL_ACTIONS:
                results.append({**record, "status": "pending"})
                continue
            if "operation" in step:
                df, data = preprocess(df.copy(deep=True), step, modeling=modeling)
            else:
                # A step may consume an earlier tabular output by ID.
                refs = [c for c in step.get("inputs", []) if c in outputs]
                source = df
                execution_step = dict(step)
                if action in {"anova_test", "hypothesis_test", "t_test"}:
                    params = dict(step.get("parameters", {}))
                    if not parameter_columns(params, GROUP_PARAMETER_KEYS) and not params.get("sample_columns"):
                        # Recover roles from an earlier completed grouping operation
                        # over these inputs; never guess roles from numeric magnitudes.
                        candidates = {}
                        for prior in plan.get("analysis_steps", []):
                            if prior["step_id"] == step_id:
                                break
                            if prior["step_id"] not in outputs or prior["action"] not in {"group_aggregation", "segmentation_analysis"}:
                                continue
                            group_cols = parameter_columns(prior.get("parameters", {}), GROUP_PARAMETER_KEYS)
                            values = [c for c in step.get("inputs", []) if c not in group_cols and c in df.columns]
                            if len(group_cols) == 1 and group_cols[0] in step.get("inputs", []) and len(values) == 1:
                                candidates[(group_cols[0], values[0])] = prior["step_id"]
                        if len(candidates) == 1:
                            (group, value), prior_id = next(iter(candidates.items()))
                            params.update(group_column=group, value_column=value, group_source_step=prior_id)
                    execution_step["parameters"] = params
                if action == "generate_visualization":
                    import re
                    from core.agent3_config import settings
                    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", step_id)
                    execution_step["parameters"] = {**step.get("parameters", {}), "_artifact_path": str(
                        settings.OUTPUT_DIR / state["run_id"] / "figures" / f"step_{safe_id}.png")}
                if refs:
                    if len(refs) != 1 or "records" not in outputs[refs[0]]:
                        raise ValueError("A prior step input must identify one tabular output.")
                    if outputs[refs[0]].get("truncated"):
                        raise ValueError("This prior output exceeds 1,000 rows; consuming a truncated preview would give incorrect results. Reduce the upstream result first.")
                    import pandas as pd
                    source = pd.DataFrame(outputs[refs[0]]["records"])
                    execution_step["inputs"] = [c for c in step["inputs"] if c not in refs] or list(source.columns)
                data = analyze(source, execution_step)
            outputs[step_id] = data
            if "p_value" in data and "test" in data:
                statistical.append(data)
            results.append({**record, "status": "completed", "data": data})
        except Exception as exc:
            failed.add(step_id)
            message = f"{step_id} ({action}): {exc}"
            errors.append(message)
            results.append({**record, "status": "error", "error": message})
    return {"input_df": df, "step_results": results, "errors": errors,
            "statistical_results": statistical}


def finalize_plan_node(state):
    results = []
    errors = list(state.get("errors", []))
    models = state.get("model_records", [])
    for record in state.get("step_results", []):
        record = dict(record)
        if record["status"] == "pending":
            if models and not errors:
                action = record["action"]
                if action == "feature_importance":
                    data = {m["name"]: m.get("feature_importance", {}) for m in models}
                    if not any(data.values()):
                        message = f"{record['step_id']}: Trained models do not provide feature importance."
                        errors.append(message)
                        record.update(status="error", error=message)
                        results.append(record)
                        continue
                elif action == "cross_validation":
                    data = {m["name"]: m.get("cv_scores", {}) for m in models}
                elif action == "evaluate_model":
                    data = {m["name"]: m.get("test_metrics", {}) for m in models}
                else:
                    data = state.get("comparison_results", {})
                record.update(status="completed", data=data)
            else:
                message = f"{record['step_id']}: Model operation did not produce a valid trained model."
                record.update(status="error", error=message)
                errors.append(message)
        results.append(record)
    return {"step_results": results, "errors": errors}
