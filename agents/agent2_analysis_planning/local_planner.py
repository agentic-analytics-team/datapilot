"""Fast plans for unambiguous operations over explicitly resolved schema columns."""
from core.query_intent import parse_intent
from .models import AnalysisPlan


def local_plan(context):
    question = context.get("business_question", "")
    schema = context.get("columns") or []
    intent = parse_intent(question, schema, context.get("numerical_columns") or [], context.get("temporal_columns") or [])
    if intent is None:
        return None
    if intent.operation == "train_forecasting_model":
        from .forecasting import calendar_forecast_plan
        plan = calendar_forecast_plan(context)
        if plan:
            plan.generation_mode = "schema"
            plan.risks_and_assumptions = [r for r in plan.risks_and_assumptions if "after model-output" not in r.description]
        return plan
    models = []
    evaluation = {}
    if intent.problem_type.startswith("predictive"):
        classification = intent.problem_type == "predictive_classification"
        names = ["logistic_regression", "random_forest"] if classification else ["linear_regression", "random_forest"]
        models = [{"name": n, "purpose": "Baseline" if i == 0 else "Candidate", "reason": "Compare on held-out observations."} for i,n in enumerate(names)]
        evaluation = {"metrics": ["accuracy", "f1", "roc_auc"] if classification else ["rmse", "mae", "r2"],
                      "validation_method": "Stratified holdout and cross-validation" if classification else "Holdout and cross-validation",
                      "selection_criteria": "Highest held-out accuracy" if classification else "Lowest held-out RMSE"}
    elif intent.problem_type == "clustering":
        models = [{"name": "kmeans", "purpose": "Segmentation", "reason": "Compare cluster separation across candidate k values."}]
        evaluation = {"metrics": ["silhouette", "davies_bouldin"], "validation_method": "Candidate k comparison", "selection_criteria": "Highest silhouette with viable cluster sizes"}
    features = [c for c in intent.columns if c != intent.target]
    plan = AnalysisPlan.model_validate({
        "business_objective": question, "generation_mode": "schema", "problem_type": intent.problem_type, "target_variable": intent.target,
        "feature_columns": features,
        "analytical_approach": {"primary_method": intent.operation.replace("_", " "),
                                "justification": "The question and exact schema columns determine this allowlisted operation."},
        "preprocessing_steps": [],
        "analysis_steps": [{"step_id": "A1", "name": question, "action": intent.operation,
                            "inputs": intent.columns, "parameters": intent.parameters, "depends_on": [],
                            "reason": "Compute the requested result from supplied observations.", "expected_output": "Computed values with exact column labels and evaluation details."}],
        "candidate_algorithms": models, "evaluation_strategy": evaluation,
        "risks_and_assumptions": [{"category": "limitation", "description": "Observed relationships do not establish causation.",
                                   "mitigation": "Keep causal claims separate from the computed associations."}], "status": "ready"})
    return plan
