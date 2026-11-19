"""
Pydantic schemas and serialization contracts for Agent 3 (Analytics & ML Agent).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Literal, Optional, Union
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field


class InputContractError(Exception):
    """Raised when upstream LangGraph state violates input contract."""
    pass


def convert_numpy_types(obj: Any) -> Any:
    """
    Recursively convert NumPy scalars and arrays to native Python types
    to guarantee safe JSON serialization.
    """
    if obj is None or obj is pd.NA or obj is pd.NaT:
        return None
    elif isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    elif isinstance(obj, (np.integer, int)):
        return int(obj)
    elif isinstance(obj, (np.floating, float)):
        if not math.isfinite(obj):
            return None
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return [convert_numpy_types(x) for x in obj.tolist()]
    elif isinstance(obj, (pd.Timestamp, pd.Period)):
        return str(obj)
    elif isinstance(obj, dict):
        return {str(k): convert_numpy_types(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple, set)):
        return [convert_numpy_types(x) for x in obj]
    return obj


# ---------------------------------------------------------------------------
# Upstream Agent 1 Schemas
# ---------------------------------------------------------------------------

class DataProfile(BaseModel):
    model_config = ConfigDict(extra="ignore")
    rows: int
    columns: int
    dtypes: Dict[str, str]
    numeric_columns: List[str]
    categorical_columns: List[str]
    missing_pct: Dict[str, float] = Field(default_factory=dict)
    duplicate_rows: int = 0
    unique_counts: Dict[str, int] = Field(default_factory=dict)
    memory_mb: float = 0.0


class DataQualityIssue(BaseModel):
    model_config = ConfigDict(extra="ignore")
    issue: str
    column: Optional[str] = None
    count: Optional[int] = None
    pct: Optional[float] = None
    severity: Optional[str] = "medium"


class ExcludedColumn(BaseModel):
    model_config = ConfigDict(extra="ignore")
    column: str
    reason: str


class Agent1Output(BaseModel):
    model_config = ConfigDict(extra="ignore")
    agent: Optional[str] = "business_data_understanding"
    schema_version: Optional[str] = "1.0"
    business_question: str
    business_objective: str
    data_profile: DataProfile
    data_quality_issues: List[DataQualityIssue] = Field(default_factory=list)
    target_variable: Optional[str] = None
    problem_type: Literal["classification", "regression", "clustering", "time_series", "descriptive"]
    relevant_features: List[str]
    excluded_columns: List[ExcludedColumn] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Upstream Agent 2 Schemas
# ---------------------------------------------------------------------------

class PlanStep(BaseModel):
    model_config = ConfigDict(extra="ignore")
    step: int
    id: str
    type: str # Tolerates unknown step types so they can be skipped with warning
    description: str
    params: Dict[str, Any] = Field(default_factory=dict)


class StatTechnique(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str
    variables: List[str]
    hypothesis: str


class MLAlgorithm(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str
    role: Literal["baseline", "candidate"]
    notes: Optional[str] = None


class PreprocessingStep(BaseModel):
    model_config = ConfigDict(extra="ignore")
    step: str
    columns: Optional[List[str]] = None
    params: Optional[Dict[str, Any]] = None
    applied: bool = False


class CVConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")
    strategy: str
    folds: int = 5


class SplitConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")
    strategy: str
    test_size: Optional[float] = None
    test_horizon_days: Optional[int] = None


class EvaluationMetrics(BaseModel):
    model_config = ConfigDict(extra="ignore")
    primary: str
    secondary: List[str] = Field(default_factory=list)
    cv: Optional[CVConfig] = None
    split: Optional[SplitConfig] = None
    k_range: Optional[List[int]] = None
    time_column: Optional[str] = None
    frequency: Optional[str] = None
    random_state: Optional[int] = 42


class Agent2Output(BaseModel):
    model_config = ConfigDict(extra="ignore")
    agent: Optional[str] = "analysis_planning"
    schema_version: Optional[str] = "1.0"
    analysis_plan: List[PlanStep]
    statistical_techniques: List[StatTechnique] = Field(default_factory=list)
    ml_algorithms: List[MLAlgorithm] = Field(default_factory=list)
    preprocessing_steps: List[PreprocessingStep] = Field(default_factory=list)
    evaluation_metrics: EvaluationMetrics


# ---------------------------------------------------------------------------
# Output Contract: AnalyticsResults
# ---------------------------------------------------------------------------

class StatisticalResult(BaseModel):
    model_config = ConfigDict(extra="ignore")
    test: str
    hypothesis: str
    statistic: float
    p_value: float
    effect_size: Optional[float] = None
    conclusion: str
    assumptions_checked: Dict[str, Any] = Field(default_factory=dict)


class ModelArtifact(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str
    params: Dict[str, Any] = Field(default_factory=dict)
    cv_scores: Dict[str, float] = Field(default_factory=dict)
    test_metrics: Dict[str, float] = Field(default_factory=dict)
    train_time_s: float = 0.0
    artifact_path: Optional[str] = None
    feature_importance: Optional[Dict[str, float]] = None


class ModelComparison(BaseModel):
    model_config = ConfigDict(extra="ignore")
    ranked_table: List[Dict[str, Any]]
    best_model: str
    justification: str


class VisualizationArtifact(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    title: str
    path: str
    description: str
    kind: str


class RunMetadata(BaseModel):
    model_config = ConfigDict(extra="ignore")
    run_id: str
    scenario: Optional[str] = None
    timestamp_start: str
    timestamp_end: str
    duration_seconds: float
    random_seed: int = 42
    library_versions: Dict[str, str] = Field(default_factory=dict)
    llm_model_used: Optional[str] = None
    llm_token_usage: Dict[str, int] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)


class AnalyticsResults(BaseModel):
    model_config = ConfigDict(extra="ignore")
    eda: Dict[str, Any]
    statistical_results: List[StatisticalResult]
    models: List[ModelArtifact]
    model_comparison: ModelComparison
    predictions: Optional[Dict[str, Any]] = None
    visualizations: List[VisualizationArtifact]
    run_metadata: RunMetadata
    narration: Optional[str] = None
    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    status: str = "completed"
    step_results: List[Dict[str, Any]] = Field(default_factory=list)
    analysis_plan: Optional[Dict[str, Any]] = None
    future_forecast: Optional[Dict[str, Any]] = None
