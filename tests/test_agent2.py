"""
Comprehensive test suite for Agent 2 --- Analysis Planning Agent.

All tests mock the LLM so they run without API calls.
"""

from __future__ import annotations

import json
import sys
import os
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.agent1_models import Agent1Output
from agents.agent2_analysis_planning.models import (
    AnalysisPlan,
    AnalysisStep,
    PreprocessingStep,
    SUPPORTED_ANALYSIS_OPS,
    SUPPORTED_PREPROCESSING_OPS,
    SUPPORTED_PROBLEM_TYPES,
)
def build_sample_agent1_output(question="Why did sales decline in Q2?"):
    names=["order_date","revenue","quantity","discount","region","product_category","churned"]
    numeric=["revenue","quantity","discount"]
    return Agent1Output(business_question=question,business_objective="Investigate Q2 revenue decline",row_count=12500,column_count=len(names),
        columns=[{"name":n,"dtype":"float64" if n in numeric else "object","non_null_count":12500,"unique_count":10} for n in names],
        numerical_columns=numeric,categorical_columns=["region","product_category","churned"],temporal_columns=["order_date"],
        suggested_features=["revenue","quantity","discount","region","product_category"])


def native_state(sample):
    return {"business_question":sample["business_question"],
            "dataset_profile":{"summary":{"rows":sample["row_count"],"numeric_columns":sample["numerical_columns"],
                "categorical_columns":sample["categorical_columns"],"datetime_columns":sample["temporal_columns"]},"columns":sample["columns"]},
            "quality_report":[],"question_analysis":{"business_objective":sample["business_objective"],"problem_type":"diagnostic",
                "target_variable":None,"relevant_features":sample["suggested_features"],"time_column":"order_date"}}
from agents.agent2_analysis_planning.agent2 import (
    MAX_RETRIES,
    _build_system_prompt,
    _build_user_prompt,
    _parse_llm_response,
    generate_analysis_plan,
    run_agent2,
)


# =====================================================================
# Fixtures
# =====================================================================

@pytest.fixture
def sample_agent1_output() -> dict[str, Any]:
    """Serialised Agent 1 output for the 'sales decline' question."""
    return build_sample_agent1_output("Why did sales decline in Q2?").model_dump()


@pytest.fixture
def valid_plan_dict() -> dict[str, Any]:
    """A minimal valid plan dictionary that passes AnalysisPlan validation."""
    return {
        "business_objective": "Investigate Q2 revenue decline",
        "problem_type": "diagnostic",
        "target_variable": None,
        "feature_columns": ["product_category", "region", "quantity", "discount"],
        "analytical_approach": {
            "primary_method": "Diagnostic time-series comparison with group breakdowns",
            "justification": "The question asks why revenue declined, requiring comparison across periods.",
            "alternative_methods": ["Correlation analysis"],
        },
        "preprocessing_steps": [
            {
                "step_id": "P1",
                "operation": "handle_missing_values",
                "columns": ["revenue", "region"],
                "parameters": {"strategy": "median_for_numeric_mode_for_categorical"},
                "reason": "20 nulls in revenue and 10 in region need imputation.",
                "validation": "Confirm zero nulls in revenue and region after imputation.",
            },
            {
                "step_id": "P2",
                "operation": "parse_dates",
                "columns": ["order_date"],
                "parameters": {"format": "auto"},
                "reason": "order_date is stored as string; needed as datetime for time analysis.",
                "validation": "order_date dtype should be datetime64.",
            },
        ],
        "analysis_steps": [
            {
                "step_id": "A1",
                "name": "Monthly revenue trend",
                "action": "trend_analysis",
                "inputs": ["order_date", "revenue"],
                "parameters": {"granularity": "monthly"},
                "reason": "Compare Q1 vs Q2 revenue month by month.",
                "expected_output": "Line chart and table of monthly revenue.",
                "depends_on": ["P1", "P2"],
            },
            {
                "step_id": "A2",
                "name": "Revenue by product category",
                "action": "group_aggregation",
                "inputs": ["product_category", "revenue"],
                "parameters": {"group_by": "product_category", "agg": "sum"},
                "reason": "Identify which categories contributed to the decline.",
                "expected_output": "Bar chart and table of revenue per category per quarter.",
                "depends_on": ["P1"],
            },
        ],
        "candidate_algorithms": [],
        "evaluation_strategy": {
            "metrics": ["revenue_change_pct", "contribution_margin"],
            "validation_method": "reconciliation_against_source_totals",
            "selection_criteria": "Identify factors with largest absolute change in Q2.",
        },
        "risks_and_assumptions": [
            {
                "category": "assumption",
                "description": "Revenue figures in the dataset are accurate and complete.",
                "mitigation": "Cross-check totals against known benchmarks.",
            },
        ],
        "expected_deliverables": [
            "Monthly revenue trend chart",
            "Revenue breakdown by category and region",
            "Summary of key factors associated with Q2 decline",
        ],
        "status": "ready",
        "clarification_questions": [],
    }


def _make_mock_llm(response_content: str) -> MagicMock:
    """Create a mock LLM that returns the given content."""
    mock_llm = MagicMock()
    mock_llm.bind.return_value = mock_llm
    mock_response = MagicMock()
    mock_response.content = response_content
    mock_llm.invoke.return_value = mock_response
    return mock_llm


# =====================================================================
# 1. Valid Agent 1 output → valid plan
# =====================================================================

class TestValidPlanGeneration:
    """Test that a valid Agent 1 output produces a valid plan."""

    def test_valid_plan_from_sample_output(
        self, sample_agent1_output: dict, valid_plan_dict: dict
    ):
        mock_llm = _make_mock_llm(json.dumps(valid_plan_dict))
        plan = generate_analysis_plan(sample_agent1_output, llm=mock_llm)
        assert isinstance(plan, AnalysisPlan)
        assert plan.status == "ready"
        assert plan.problem_type in SUPPORTED_PROBLEM_TYPES
        assert len(plan.preprocessing_steps) > 0
        assert len(plan.analysis_steps) > 0

    def test_plan_preserves_business_objective(
        self, sample_agent1_output: dict, valid_plan_dict: dict
    ):
        mock_llm = _make_mock_llm(json.dumps(valid_plan_dict))
        plan = generate_analysis_plan(sample_agent1_output, llm=mock_llm)
        assert plan.business_objective != ""


# =====================================================================
# 2. Missing / incomplete Agent 1 output
# =====================================================================

class TestMissingAgent1Output:
    def test_run_agent2_no_agent1_output(self):
        result=run_agent2({"business_question":"test"})
        assert result.get("errors") and "analysis_plan" not in result

    def test_run_agent2_invalid_agent1_output(self):
        result=run_agent2({"dataset_profile":{"columns":[]}})
        assert result.get("errors") and "analysis_plan" not in result

    def test_run_agent2_agent1_error_status(self, sample_agent1_output):
        result=run_agent2({"errors":["Agent 1 failed"]})
        assert result["errors"][0]=="Agent 1 failed" and "analysis_plan" not in result


# =====================================================================
# 3. Missing target variable
# =====================================================================

class TestMissingTargetVariable:
    """Test plan generation when no target variable is available."""

    def test_plan_with_no_target_uses_descriptive(
        self, sample_agent1_output: dict
    ):
        plan_dict = {
            "business_objective": "Investigate Q2 decline",
            "problem_type": "diagnostic",
            "target_variable": None,
            "feature_columns": ["product_category", "region"],
            "analytical_approach": {
                "primary_method": "Diagnostic comparison",
                "justification": "No prediction target; diagnostic is appropriate.",
                "alternative_methods": [],
            },
            "preprocessing_steps": [
                {
                    "step_id": "P1",
                    "operation": "parse_dates",
                    "columns": ["order_date"],
                    "parameters": {},
                    "reason": "Needed for time analysis.",
                    "validation": "dtype is datetime64.",
                },
            ],
            "analysis_steps": [
                {
                    "step_id": "A1",
                    "name": "Descriptive stats",
                    "action": "descriptive_statistics",
                    "inputs": ["revenue"],
                    "parameters": {},
                    "reason": "Baseline statistics.",
                    "expected_output": "Summary table.",
                    "depends_on": [],
                },
            ],
            "candidate_algorithms": [],
            "evaluation_strategy": {"metrics": [], "validation_method": "", "selection_criteria": ""},
            "risks_and_assumptions": [],
            "expected_deliverables": ["Descriptive report"],
            "status": "ready",
            "clarification_questions": [],
        }
        mock_llm = _make_mock_llm(json.dumps(plan_dict))
        plan = generate_analysis_plan(sample_agent1_output, llm=mock_llm)
        assert plan.target_variable is None
        assert plan.problem_type in {"descriptive", "diagnostic", "exploratory"}


# =====================================================================
# 4. Descriptive question (no ML)
# =====================================================================

class TestDescriptiveQuestion:
    """Test that descriptive questions produce plans without ML."""

    def test_descriptive_plan_has_no_ml_algorithms(self, sample_agent1_output: dict):
        plan_dict = {
            "business_objective": "Summarise monthly sales.",
            "problem_type": "descriptive",
            "target_variable": None,
            "feature_columns": [],
            "analytical_approach": {
                "primary_method": "Descriptive aggregation",
                "justification": "The question asks what happened, not prediction.",
                "alternative_methods": [],
            },
            "preprocessing_steps": [],
            "analysis_steps": [
                {
                    "step_id": "A1",
                    "name": "Monthly totals",
                    "action": "group_aggregation",
                    "inputs": ["order_date", "revenue"],
                    "parameters": {},
                    "reason": "Aggregate by month.",
                    "expected_output": "Table.",
                    "depends_on": [],
                },
            ],
            "candidate_algorithms": [],
            "evaluation_strategy": {"metrics": [], "validation_method": "", "selection_criteria": ""},
            "risks_and_assumptions": [],
            "expected_deliverables": ["Monthly summary"],
            "status": "ready",
            "clarification_questions": [],
        }
        mock_llm = _make_mock_llm(json.dumps(plan_dict))
        plan = generate_analysis_plan(sample_agent1_output, llm=mock_llm)
        assert plan.problem_type == "descriptive"
        assert len(plan.candidate_algorithms) == 0


# =====================================================================
# 5. Classification / Regression question
# =====================================================================

class TestPredictiveQuestion:
    """Test plan for classification / regression questions."""

    def test_classification_plan(self, sample_agent1_output: dict):
        plan_dict = {
            "business_objective": "Predict customer churn.",
            "problem_type": "predictive_classification",
            "target_variable": "churned",
            "feature_columns": ["revenue", "quantity", "discount"],
            "analytical_approach": {
                "primary_method": "Binary classification",
                "justification": "Target is binary; classification is appropriate.",
                "alternative_methods": ["Logistic Regression"],
            },
            "preprocessing_steps": [
                {
                    "step_id": "P1",
                    "operation": "handle_missing_values",
                    "columns": ["revenue"],
                    "parameters": {"strategy": "median"},
                    "reason": "Missing values.",
                    "validation": "No nulls.",
                },
                {
                    "step_id": "P2",
                    "operation": "split_train_test",
                    "columns": [],
                    "parameters": {"test_size": 0.2, "random_state": 42},
                    "reason": "Need separate evaluation set.",
                    "validation": "Check split ratio.",
                },
            ],
            "analysis_steps": [
                {
                    "step_id": "A1",
                    "name": "Train classifier",
                    "action": "train_classifier",
                    "inputs": ["revenue", "quantity", "discount"],
                    "parameters": {"model": "RandomForest"},
                    "reason": "Train baseline.",
                    "expected_output": "Trained model.",
                    "depends_on": ["P2"],
                },
                {
                    "step_id": "A2",
                    "name": "Evaluate",
                    "action": "evaluate_model",
                    "inputs": [],
                    "parameters": {},
                    "reason": "Measure performance.",
                    "expected_output": "Metrics dict.",
                    "depends_on": ["A1"],
                },
            ],
            "candidate_algorithms": [
                {
                    "name": "Random Forest",
                    "purpose": "Classification",
                    "reason": "Robust baseline.",
                    "required_inputs": ["revenue", "quantity", "discount"],
                    "important_parameters": {"n_estimators": 100},
                    "assumptions": ["i.i.d. samples"],
                    "limitations": ["May overfit small data"],
                    "expected_outputs": ["class probabilities"],
                },
            ],
            "evaluation_strategy": {
                "metrics": ["precision", "recall", "f1_score", "roc_auc"],
                "validation_method": "stratified_5_fold_cross_validation",
                "selection_criteria": "Highest F1 on validation set.",
            },
            "risks_and_assumptions": [],
            "expected_deliverables": ["Classification report"],
            "status": "ready",
            "clarification_questions": [],
        }
        mock_llm = _make_mock_llm(json.dumps(plan_dict))
        plan = generate_analysis_plan(sample_agent1_output, llm=mock_llm)
        assert plan.problem_type == "predictive_classification"
        assert plan.target_variable == "churned"
        assert len(plan.candidate_algorithms) >= 1

    def test_regression_plan(self, sample_agent1_output: dict):
        plan_dict = {
            "business_objective": "Predict revenue per order.",
            "problem_type": "predictive_regression",
            "target_variable": "revenue",
            "feature_columns": ["quantity", "discount", "product_category"],
            "analytical_approach": {
                "primary_method": "Regression modelling",
                "justification": "Target is continuous.",
                "alternative_methods": [],
            },
            "preprocessing_steps": [],
            "analysis_steps": [
                {
                    "step_id": "A1",
                    "name": "Train regressor",
                    "action": "train_regressor",
                    "inputs": ["quantity", "discount"],
                    "parameters": {},
                    "reason": "Predict revenue.",
                    "expected_output": "Trained model.",
                    "depends_on": [],
                },
            ],
            "candidate_algorithms": [
                {
                    "name": "Linear Regression",
                    "purpose": "Regression",
                    "reason": "Interpretable baseline.",
                    "required_inputs": [],
                    "important_parameters": {},
                    "assumptions": ["Linearity"],
                    "limitations": ["Cannot capture non-linear patterns"],
                    "expected_outputs": ["coefficients", "predictions"],
                },
            ],
            "evaluation_strategy": {
                "metrics": ["mae", "rmse", "r2"],
                "validation_method": "5_fold_cross_validation",
                "selection_criteria": "Lowest RMSE.",
            },
            "risks_and_assumptions": [],
            "expected_deliverables": ["Regression report"],
            "status": "ready",
            "clarification_questions": [],
        }
        mock_llm = _make_mock_llm(json.dumps(plan_dict))
        plan = generate_analysis_plan(sample_agent1_output, llm=mock_llm)
        assert plan.problem_type == "predictive_regression"
        assert plan.target_variable == "revenue"


# =====================================================================
# 6. Forecasting question
# =====================================================================

class TestForecastingQuestion:
    """Test plan for time-series forecasting."""

    def test_forecasting_plan(self, sample_agent1_output: dict):
        plan_dict = {
            "business_objective": "Forecast Q3 revenue.",
            "problem_type": "time_series_forecasting",
            "target_variable": "revenue",
            "feature_columns": ["order_date"],
            "analytical_approach": {
                "primary_method": "Time-series forecasting",
                "justification": "Question asks about future values.",
                "alternative_methods": ["ARIMA"],
            },
            "preprocessing_steps": [
                {
                    "step_id": "P1",
                    "operation": "parse_dates",
                    "columns": ["order_date"],
                    "parameters": {},
                    "reason": "Need datetime for temporal ordering.",
                    "validation": "dtype is datetime64.",
                },
                {
                    "step_id": "P2",
                    "operation": "create_time_features",
                    "columns": ["order_date"],
                    "parameters": {},
                    "reason": "Extract month, day_of_week, etc.",
                    "validation": "New columns created.",
                },
            ],
            "analysis_steps": [
                {
                    "step_id": "A1",
                    "name": "Time series decomposition",
                    "action": "time_series_decomposition",
                    "inputs": ["order_date", "revenue"],
                    "parameters": {},
                    "reason": "Understand trend and seasonality.",
                    "expected_output": "Decomposition plot.",
                    "depends_on": ["P1"],
                },
                {
                    "step_id": "A2",
                    "name": "Train forecasting model",
                    "action": "train_forecasting_model",
                    "inputs": ["order_date", "revenue"],
                    "parameters": {"horizon": "3_months"},
                    "reason": "Forecast Q3.",
                    "expected_output": "Forecast values.",
                    "depends_on": ["A1"],
                },
            ],
            "candidate_algorithms": [
                {
                    "name": "Prophet",
                    "purpose": "Forecasting",
                    "reason": "Handles seasonality well.",
                    "required_inputs": ["order_date", "revenue"],
                    "important_parameters": {"seasonality_mode": "multiplicative"},
                    "assumptions": ["Regular time intervals"],
                    "limitations": ["Needs sufficient history"],
                    "expected_outputs": ["forecast", "confidence intervals"],
                },
            ],
            "evaluation_strategy": {
                "metrics": ["mae", "mape"],
                "validation_method": "chronological_train_test_split",
                "selection_criteria": "Lowest MAE on holdout.",
            },
            "risks_and_assumptions": [
                {
                    "category": "assumption",
                    "description": "Historical patterns will continue.",
                    "mitigation": "Monitor forecast vs actuals.",
                },
            ],
            "expected_deliverables": ["Forecast chart", "Prediction intervals"],
            "status": "ready",
            "clarification_questions": [],
        }
        mock_llm = _make_mock_llm(json.dumps(plan_dict))
        plan = generate_analysis_plan(sample_agent1_output, llm=mock_llm)
        assert plan.problem_type == "time_series_forecasting"
        # Forecasting should use chronological validation
        assert "chronological" in plan.evaluation_strategy.validation_method.lower()


# =====================================================================
# 7. Invalid LLM output
# =====================================================================

class TestInvalidLLMOutput:
    """Test handling of malformed LLM responses."""

    def test_non_json_response_raises(self, sample_agent1_output: dict):
        mock_llm = _make_mock_llm("This is not JSON at all.")
        with pytest.raises(RuntimeError, match="failed to produce a valid plan"):
            generate_analysis_plan(sample_agent1_output, llm=mock_llm)

    def test_json_missing_required_fields(self, sample_agent1_output: dict):
        incomplete = json.dumps({"business_objective": "test"})
        mock_llm = _make_mock_llm(incomplete)
        with pytest.raises(RuntimeError):
            generate_analysis_plan(sample_agent1_output, llm=mock_llm)

    def test_json_with_markdown_fences(
        self, sample_agent1_output: dict, valid_plan_dict: dict
    ):
        """LLM sometimes wraps JSON in ```json ... ``` — parser should handle it."""
        fenced = "```json\n" + json.dumps(valid_plan_dict) + "\n```"
        mock_llm = _make_mock_llm(fenced)
        plan = generate_analysis_plan(sample_agent1_output, llm=mock_llm)
        assert isinstance(plan, AnalysisPlan)


# =====================================================================
# 8. Unsupported operations
# =====================================================================

class TestUnsupportedOperations:
    """Test that unsupported operations are rejected by Pydantic."""

    def test_unsupported_preprocessing_op(self):
        with pytest.raises(ValidationError, match="Unsupported preprocessing"):
            PreprocessingStep(
                step_id="P1",
                operation="execute_arbitrary_sql",
                reason="test",
            )

    def test_unsupported_analysis_action(self):
        with pytest.raises(ValidationError, match="Unsupported analysis"):
            AnalysisStep(
                step_id="A1",
                name="bad",
                action="run_raw_python_code",
                reason="test",
            )

    def test_unsupported_problem_type(self):
        with pytest.raises(ValidationError, match="Unsupported problem type"):
            AnalysisPlan(
                business_objective="test",
                problem_type="magic_prediction",
                analytical_approach={
                    "primary_method": "x",
                    "justification": "y",
                },
            )


# =====================================================================
# 9. LLM failure and retry limits
# =====================================================================

class TestRetryBehaviour:
    """Test bounded retries on LLM errors."""

    def test_retries_on_json_error(self, sample_agent1_output: dict):
        mock_llm = _make_mock_llm("not json")
        with pytest.raises(RuntimeError, match=f"after {MAX_RETRIES} attempts"):
            generate_analysis_plan(sample_agent1_output, llm=mock_llm)
        assert mock_llm.invoke.call_count == MAX_RETRIES

    def test_retries_on_llm_exception(self, sample_agent1_output: dict):
        mock_llm = MagicMock()
        mock_llm.bind.return_value = mock_llm
        mock_llm.invoke.side_effect = Exception("API timeout")
        with pytest.raises(RuntimeError, match=f"after {MAX_RETRIES} attempts"):
            generate_analysis_plan(sample_agent1_output, llm=mock_llm)
        assert mock_llm.invoke.call_count == MAX_RETRIES

    def test_succeeds_after_initial_failure(
        self, sample_agent1_output: dict, valid_plan_dict: dict
    ):
        """First call fails, second succeeds."""
        mock_llm = MagicMock()
        mock_llm.bind.return_value = mock_llm
        bad_response = MagicMock()
        bad_response.content = "broken"
        good_response = MagicMock()
        good_response.content = json.dumps(valid_plan_dict)
        mock_llm.invoke.side_effect = [bad_response, good_response]

        plan = generate_analysis_plan(sample_agent1_output, llm=mock_llm)
        assert plan.status == "ready"
        assert mock_llm.invoke.call_count == 2


# =====================================================================
# 10. LangGraph state updates and routing
# =====================================================================

class TestLangGraphIntegration:
    def test_successful_state_update(self,sample_agent1_output,valid_plan_dict):
        with patch("agents.agent2_analysis_planning.agent2.generate_analysis_plan",return_value=AnalysisPlan.model_validate(valid_plan_dict)):
            result=run_agent2(native_state(sample_agent1_output))
        assert not result.get("errors") and result["analysis_plan"]["status"]=="ready"

    def test_error_state_on_missing_input(self):
        assert run_agent2({}).get("errors")

    def test_routing_ready_goes_to_agent3(self):
        from core.routing import route_after_agent2
        assert route_after_agent2({"analysis_plan":{"status":"ready"}})=="agent3"

    def test_routing_clarification(self):
        from core.routing import route_after_agent2
        assert route_after_agent2({"analysis_plan":{"status":"needs_clarification"}})=="clarification_handler"

    def test_routing_error(self):
        from core.routing import route_after_agent2
        assert route_after_agent2({"errors":["failed"]})=="error_handler"


# =====================================================================
# 11. Agent 2 → Agent 3 compatibility
# =====================================================================

class TestAgent2Agent3Compatibility:
    def test_agent3_accepts_valid_plan(self,valid_plan_dict,tmp_path,monkeypatch):
        import pandas as pd
        from agents.agent3_analytics_ml.agent import run_agent3
        from core.agent3_config import settings
        monkeypatch.setattr(settings,"OUTPUT_DIR",tmp_path)
        monkeypatch.setenv("AGENT3_USE_LLM","false")
        data=pd.DataFrame({"order_date":pd.date_range("2025-01-01",periods=40),"revenue":range(40),
            "quantity":[1,2]*20,"discount":[0,5]*20,"region":["East","West"]*20,"product_category":["A","B"]*20})
        result=run_agent3({"analysis_plan":valid_plan_dict,"dataset":data,"business_question":"Analyze revenue"})
        assert not result.get("errors") and result["analysis_results"]["status"]=="completed"

    def test_agent3_rejects_missing_plan(self):
        from agents.agent3_analytics_ml.agent import run_agent3
        assert run_agent3({})["analysis_results"]["status"]=="skipped"

    def test_agent3_rejects_not_ready_plan(self,valid_plan_dict):
        from agents.agent3_analytics_ml.agent import run_agent3
        valid_plan_dict["status"]="needs_clarification"
        valid_plan_dict["clarification_questions"]=["Which comparison period should be used?"]
        assert run_agent3({"analysis_plan":valid_plan_dict})["analysis_results"]["status"]=="skipped"


# =====================================================================
# Additional edge-case tests
# =====================================================================

class TestPromptConstruction:
    """Test that prompts are built correctly."""

    def test_system_prompt_contains_allowlists(self):
        prompt = _build_system_prompt()
        for op in ["handle_missing_values", "train_classifier"]:
            assert op in prompt

    def test_user_prompt_embeds_agent1_json(self, sample_agent1_output: dict):
        prompt = _build_user_prompt(sample_agent1_output)
        assert "order_date" in prompt
        assert "revenue" in prompt

    def test_parse_clean_json(self, valid_plan_dict: dict):
        raw = json.dumps(valid_plan_dict)
        parsed = _parse_llm_response(raw)
        assert parsed["status"] == "ready"

    def test_parse_fenced_json(self, valid_plan_dict: dict):
        raw = "```json\n" + json.dumps(valid_plan_dict) + "\n```"
        parsed = _parse_llm_response(raw)
        assert parsed["status"] == "ready"


class TestPydanticModels:
    """Test model validation directly."""

    def test_agent1_output_validates(self):
        output = build_sample_agent1_output()
        assert output.status == "completed"
        assert output.row_count == 12_500

    def test_analysis_plan_minimal(self):
        plan = AnalysisPlan(
            business_objective="test",
            problem_type="descriptive",
            analytical_approach={
                "primary_method": "stats",
                "justification": "fits the question",
            },
        )
        assert plan.status == "ready"

    def test_supported_ops_are_not_empty(self):
        assert len(SUPPORTED_PREPROCESSING_OPS) > 0
        assert len(SUPPORTED_ANALYSIS_OPS) > 0
        assert len(SUPPORTED_PROBLEM_TYPES) > 0
