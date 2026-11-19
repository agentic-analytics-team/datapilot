"""
Pydantic models for Agent 2 (Analysis Planning) output.

Defines the validated analysis plan schema that Agent 2 generates
and Agent 3 consumes. The models validate operation names, required
fields, unique step IDs, dependencies, and execution order.

Agent 2 creates the plan only. Agent 3 is responsible for execution.
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


# ---------------------------------------------------------------------------
# Allowlists — Agent 3 maps these names to real Python functions
# ---------------------------------------------------------------------------

SUPPORTED_PREPROCESSING_OPS: set[str] = {
    "handle_missing_values",
    "remove_duplicates",
    "detect_outliers",
    "treat_outliers",
    "correct_dtypes",
    "parse_dates",
    "encode_categorical",
    "scale_numerical",
    "engineer_features",
    "select_features",
    "handle_class_imbalance",
    "split_train_test",
    "validate_no_leakage",
    "create_time_features",
    "bin_numerical",
    "log_transform",
    "filter_rows",
    "aggregate",
    "rename_columns",
}

SUPPORTED_ANALYSIS_OPS: set[str] = {
    "descriptive_statistics",
    "group_aggregation",
    "trend_analysis",
    "correlation_analysis",
    "distribution_analysis",
    "hypothesis_test",
    "chi_square_test",
    "t_test",
    "anova_test",
    "crosstab",
    "time_series_decomposition",
    "seasonal_analysis",
    "train_classifier",
    "train_regressor",
    "train_clustering",
    "train_forecasting_model",
    "evaluate_model",
    "compare_models",
    "feature_importance",
    "cross_validation",
    "generate_visualization",
    "generate_pivot_table",
    "anomaly_detection",
    "segmentation_analysis",
    "cohort_analysis",
    "pareto_analysis",
    "variance_analysis",
    "reconciliation_check",
}

SUPPORTED_PROBLEM_TYPES: set[str] = {
    "descriptive",
    "diagnostic",
    "predictive_classification",
    "predictive_regression",
    "prescriptive",
    "clustering",
    "time_series_forecasting",
    "exploratory",
}

SUPPORTED_RISK_CATEGORIES: set[str] = {
    "assumption",
    "risk",
    "limitation",
    "leakage_concern",
}

SUPPORTED_PLAN_STATUSES: set[str] = {
    "ready",
    "needs_clarification",
    "error",
}


# ---------------------------------------------------------------------------
# Shared validation helpers
# ---------------------------------------------------------------------------

def _validate_non_empty_string(value: str, field_name: str) -> str:
    """Reject empty strings and normalize surrounding whitespace."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} cannot be empty or whitespace only.")
    return value.strip()


def _validate_unique_strings(values: list[str], field_name: str) -> list[str]:
    """Ensure a list contains non-empty, unique strings."""
    normalized: list[str] = []

    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"{field_name} must contain only non-empty strings."
            )
        normalized.append(value.strip())

    if len(normalized) != len(set(normalized)):
        raise ValueError(f"{field_name} cannot contain duplicates.")

    return normalized


# ---------------------------------------------------------------------------
# Sub-schemas
# ---------------------------------------------------------------------------

class PreprocessingStep(BaseModel):
    """A single preprocessing operation for Agent 3 to execute."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    step_id: str = Field(
        ...,
        description="Unique step ID, e.g. 'P1' or 'P2'.",
    )
    operation: str = Field(
        ...,
        description="Preprocessing operation name from the allowlist.",
    )
    columns: list[str] = Field(
        default_factory=list,
        description="Original or previously-derived columns used by this step.",
    )
    parameters: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Operation-specific parameters. For column-creating operations, "
            "declare generated names using features, new_column, or output_columns."
        ),
    )
    reason: str = Field(
        ...,
        description="Why this preprocessing operation is required.",
    )
    validation: str = Field(
        "",
        description="How Agent 3 should verify that this step succeeded.",
    )
    depends_on: list[str] = Field(
        default_factory=list,
        description="IDs of earlier preprocessing steps required by this step.",
    )

    @field_validator("step_id", "reason")
    @classmethod
    def required_strings_not_empty(cls, value: str, info: Any) -> str:
        return _validate_non_empty_string(value, info.field_name)

    @field_validator("operation")
    @classmethod
    def operation_must_be_supported(cls, value: str) -> str:
        value = _validate_non_empty_string(value, "operation")
        if value not in SUPPORTED_PREPROCESSING_OPS:
            raise ValueError(
                f"Unsupported preprocessing operation: '{value}'. "
                f"Allowed: {sorted(SUPPORTED_PREPROCESSING_OPS)}"
            )
        return value

    @field_validator("columns")
    @classmethod
    def columns_must_be_unique_strings(cls, value: list[str]) -> list[str]:
        return _validate_unique_strings(value, "columns")

    @field_validator("depends_on")
    @classmethod
    def dependencies_must_be_unique_strings(
        cls, value: list[str]
    ) -> list[str]:
        return _validate_unique_strings(value, "depends_on")


class AnalysisStep(BaseModel):
    """A single analytical or modelling step for Agent 3."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    step_id: str = Field(
        ...,
        description="Unique step ID, e.g. 'A1' or 'A2'.",
    )
    name: str = Field(
        ...,
        description="Human-readable analytical task name.",
    )
    action: str = Field(
        ...,
        description="Analysis action name from the allowlist.",
    )
    inputs: list[str] = Field(
        default_factory=list,
        description="Exact dataset column names or IDs of earlier step outputs.",
    )
    parameters: dict[str, Any] = Field(
        default_factory=dict,
        description="Action-specific execution parameters for Agent 3.",
    )
    reason: str = Field(
        ...,
        description="Why this analytical method was selected.",
    )
    expected_output: str = Field(
        ...,
        description="What Agent 3 is expected to produce.",
    )
    depends_on: list[str] = Field(
        default_factory=list,
        description="Step IDs whose outputs are required before this step.",
    )

    @field_validator("step_id", "name", "reason", "expected_output")
    @classmethod
    def required_strings_not_empty(cls, value: str, info: Any) -> str:
        return _validate_non_empty_string(value, info.field_name)

    @field_validator("action")
    @classmethod
    def action_must_be_supported(cls, value: str) -> str:
        value = _validate_non_empty_string(value, "action")
        if value not in SUPPORTED_ANALYSIS_OPS:
            raise ValueError(
                f"Unsupported analysis action: '{value}'. "
                f"Allowed: {sorted(SUPPORTED_ANALYSIS_OPS)}"
            )
        return value

    @field_validator("inputs")
    @classmethod
    def inputs_must_be_unique_strings(cls, value: list[str]) -> list[str]:
        return _validate_unique_strings(value, "inputs")

    @field_validator("depends_on")
    @classmethod
    def dependencies_must_be_unique_strings(
        cls, value: list[str]
    ) -> list[str]:
        return _validate_unique_strings(value, "depends_on")


class CandidateAlgorithm(BaseModel):
    """An algorithm or statistical method recommended by Agent 2."""

    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(
        ...,
        description="Algorithm name, e.g. 'Random Forest Classifier'.",
    )
    purpose: str = Field(
        ...,
        description="What the algorithm will be used for.",
    )
    reason: str = Field(
        ...,
        description="Why the algorithm was selected.",
    )
    required_inputs: list[str] = Field(
        default_factory=list,
        description="Dataset columns required by this algorithm.",
    )
    important_parameters: dict[str, Any] = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    expected_outputs: list[str] = Field(default_factory=list)

    @field_validator("name", "purpose", "reason")
    @classmethod
    def required_strings_not_empty(cls, value: str, info: Any) -> str:
        return _validate_non_empty_string(value, info.field_name)

    @field_validator("required_inputs")
    @classmethod
    def required_inputs_must_be_unique(
        cls, value: list[str]
    ) -> list[str]:
        return _validate_unique_strings(value, "required_inputs")


class AnalyticalApproach(BaseModel):
    """Top-level analytical approach and its justification."""

    model_config = ConfigDict(str_strip_whitespace=True)

    primary_method: str = Field(
        ...,
        description="Main analytical approach.",
    )
    justification: str = Field(
        ...,
        description="Why this approach fits the question and available data.",
    )
    alternative_methods: list[str] = Field(default_factory=list)

    @field_validator("primary_method", "justification")
    @classmethod
    def required_strings_not_empty(cls, value: str, info: Any) -> str:
        return _validate_non_empty_string(value, info.field_name)


class EvaluationStrategy(BaseModel):
    """How Agent 3 should evaluate analytical or model results."""

    model_config = ConfigDict(str_strip_whitespace=True)

    metrics: list[str] = Field(default_factory=list)
    validation_method: str = Field(
        "",
        description="e.g. 'k-fold cross-validation' or 'chronological split'.",
    )
    selection_criteria: str = Field(
        "",
        description="How Agent 3 selects the best result among candidates.",
    )


class RiskAssumption(BaseModel):
    """A risk, assumption, or limitation acknowledged by the plan."""

    model_config = ConfigDict(str_strip_whitespace=True)

    category: str = Field(
        ...,
        description=(
            "'assumption', 'risk', 'limitation', or 'leakage_concern'."
        ),
    )
    description: str = Field(
        ...,
        description="Description of the risk, assumption, or limitation.",
    )
    mitigation: str = Field(
        "",
        description="How Agent 3 or the analyst should handle or monitor it.",
    )

    @field_validator("category")
    @classmethod
    def category_must_be_supported(cls, value: str) -> str:
        value = _validate_non_empty_string(value, "category").lower()
        if value not in SUPPORTED_RISK_CATEGORIES:
            raise ValueError(
                f"Unsupported risk category '{value}'. "
                f"Allowed: {sorted(SUPPORTED_RISK_CATEGORIES)}"
            )
        return value

    @field_validator("description")
    @classmethod
    def description_must_not_be_empty(cls, value: str) -> str:
        return _validate_non_empty_string(value, "description")


# ---------------------------------------------------------------------------
# Top-level Agent 2 output
# ---------------------------------------------------------------------------

class AnalysisPlan(BaseModel):
    """Validated analysis plan produced by Agent 2 and consumed by Agent 3."""

    generation_mode: str = Field(default="llm", description="llm, schema or fallback; records how this plan was produced.")

    model_config = ConfigDict(
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    business_objective: str = Field(
        ...,
        description="Restated analytical objective.",
    )
    problem_type: str = Field(
        ...,
        description="One of the supported problem types.",
    )
    target_variable: Optional[str] = Field(
        None,
        description="Target column, if applicable.",
    )
    feature_columns: list[str] = Field(
        default_factory=list,
        description="Dataset columns used as model features, when applicable.",
    )

    analytical_approach: AnalyticalApproach
    preprocessing_steps: list[PreprocessingStep] = Field(
        default_factory=list
    )
    analysis_steps: list[AnalysisStep] = Field(default_factory=list)
    candidate_algorithms: list[CandidateAlgorithm] = Field(
        default_factory=list
    )
    evaluation_strategy: EvaluationStrategy = Field(
        default_factory=lambda: EvaluationStrategy(metrics=[], validation_method="", selection_criteria="")
    )

    risks_and_assumptions: list[RiskAssumption] = Field(
        default_factory=list
    )
    expected_deliverables: list[str] = Field(default_factory=list)

    status: str = Field(
        "ready",
        description="'ready', 'needs_clarification', or 'error'.",
    )
    clarification_questions: list[str] = Field(default_factory=list)

    @field_validator("business_objective")
    @classmethod
    def objective_must_not_be_empty(cls, value: str) -> str:
        return _validate_non_empty_string(value, "business_objective")

    @field_validator("problem_type")
    @classmethod
    def problem_type_must_be_supported(cls, value: str) -> str:
        value = _validate_non_empty_string(value, "problem_type")
        if value not in SUPPORTED_PROBLEM_TYPES:
            raise ValueError(
                f"Unsupported problem type: '{value}'. "
                f"Allowed: {sorted(SUPPORTED_PROBLEM_TYPES)}"
            )
        return value

    @field_validator("status")
    @classmethod
    def status_must_be_valid(cls, value: str) -> str:
        value = _validate_non_empty_string(value, "status")
        if value not in SUPPORTED_PLAN_STATUSES:
            raise ValueError(
                f"status must be one of {sorted(SUPPORTED_PLAN_STATUSES)}, "
                f"got '{value}'."
            )
        return value

    @field_validator("target_variable")
    @classmethod
    def target_variable_must_be_valid_string(
        cls, value: Optional[str]
    ) -> Optional[str]:
        if value is None:
            return None
        return _validate_non_empty_string(value, "target_variable")

    @field_validator("feature_columns")
    @classmethod
    def feature_columns_must_be_unique(
        cls, value: list[str]
    ) -> list[str]:
        return _validate_unique_strings(value, "feature_columns")

    @field_validator("expected_deliverables", "clarification_questions")
    @classmethod
    def text_lists_must_contain_non_empty_strings(
        cls, value: list[str], info: Any
    ) -> list[str]:
        normalized = []
        for item in value:
            normalized.append(
                _validate_non_empty_string(item, info.field_name)
            )
        return normalized

    @model_validator(mode="after")
    def validate_plan_integrity(self) -> "AnalysisPlan":
        """Validate step IDs, dependencies, execution order and plan consistency.

        Execution order is preprocessing_steps first, followed by analysis_steps.
        Each dependency must reference an earlier step in that combined sequence.
        This also prevents cycles and forward references.
        """
        if (
            self.target_variable is not None
            and self.target_variable in self.feature_columns
        ):
            raise ValueError(
                "target_variable cannot also appear in feature_columns."
            )

        preprocessing = self.preprocessing_steps
        analysis = self.analysis_steps
        all_steps: list[PreprocessingStep | AnalysisStep] = [*preprocessing, *analysis]

        # 1. All step IDs must be non-empty and globally unique.
        step_ids: set[str] = set()
        for step in all_steps:
            if step.step_id in step_ids:
                raise ValueError(
                    f"Duplicate step ID detected: '{step.step_id}'."
                )
            step_ids.add(step.step_id)

        # 2. Dependencies must exist and must appear earlier in the plan.
        completed: set[str] = set()
        dependency_graph: dict[str, list[str]] = {}

        for step in all_steps:
            dependencies = list(step.depends_on)
            dependency_graph[step.step_id] = dependencies

            if len(dependencies) != len(set(dependencies)):
                raise ValueError(
                    f"Step '{step.step_id}' contains duplicate dependencies."
                )

            for dependency in dependencies:
                if dependency not in step_ids:
                    raise ValueError(
                        f"Step '{step.step_id}' references non-existent "
                        f"dependency '{dependency}'."
                    )

                if dependency == step.step_id:
                    raise ValueError(
                        f"Step '{step.step_id}' cannot depend on itself."
                    )

                if dependency not in completed:
                    raise ValueError(
                        f"Execution order violation: step '{step.step_id}' "
                        f"depends on '{dependency}', which does not appear "
                        "before it in the execution sequence."
                    )

            completed.add(step.step_id)

        # 3. Explicit cycle detection. The ordering validation above already
        # rejects forward references, but this protects the graph contract too.
        visit_state: dict[str, int] = {}

        def visit(step_id: str) -> None:
            state = visit_state.get(step_id, 0)

            if state == 1:
                raise ValueError(
                    f"Circular dependency detected involving '{step_id}'."
                )
            if state == 2:
                return

            visit_state[step_id] = 1

            for dependency in dependency_graph.get(step_id, []):
                visit(dependency)

            visit_state[step_id] = 2

        for step_id in dependency_graph:
            if visit_state.get(step_id, 0) == 0:
                visit(step_id)

        # 4. A plan that needs clarification must explain what is missing.
        if self.status == "needs_clarification":
            if not self.clarification_questions:
                raise ValueError(
                    "A plan with status 'needs_clarification' must include "
                    "at least one clarification question."
                )

        return self
