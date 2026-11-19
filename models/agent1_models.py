"""
Pydantic models for Agent 1 (Business & Data Understanding) output.

These schemas define the structured data that Agent 1 produces after profiling
a dataset and interpreting the user's business question.  Agent 2 consumes
these models as its primary input.
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class ColumnProfile(BaseModel):
    """Statistical profile for a single column in the uploaded dataset."""

    name: str = Field(..., description="Column name exactly as it appears in the dataset.")
    dtype: str = Field(..., description="Detected data type, e.g. 'int64', 'float64', 'object', 'datetime64'.")
    non_null_count: int = Field(..., ge=0, description="Number of non-null values.")
    null_count: int = Field(0, ge=0, description="Number of null / missing values.")
    null_percentage: float = Field(0.0, ge=0.0, le=100.0, description="Percentage of nulls.")
    unique_count: int = Field(0, ge=0, description="Number of distinct values.")
    sample_values: list[Any] = Field(default_factory=list, description="Up to 5 example values.")
    mean: Optional[float] = None
    std: Optional[float] = None
    min_value: Optional[float] = Field(None, alias="min")
    max_value: Optional[float] = Field(None, alias="max")
    median: Optional[float] = None
    top_categories: Optional[list[str]] = None

    model_config = {"populate_by_name": True}


class DataQualityIssue(BaseModel):
    """A single data-quality concern detected by Agent 1."""

    issue_type: str = Field(
        ...,
        description="Category: 'missing_values', 'duplicates', 'outliers', "
                    "'inconsistent_types', 'high_cardinality'."
    )
    severity: str = Field("medium", description="'low', 'medium', or 'high'.")
    affected_columns: list[str] = Field(default_factory=list)
    description: str = Field("", description="Human-readable explanation.")
    suggested_action: str = Field("", description="Recommended action.")


class Agent1Output(BaseModel):
    """Complete structured output from Agent 1."""

    business_question: str = Field(..., description="The user's original business question.")
    business_objective: str = Field("", description="Interpreted business objective.")
    dataset_name: str = Field("", description="Filename of the uploaded dataset.")
    row_count: int = Field(0, ge=0)
    column_count: int = Field(0, ge=0)
    columns: list[ColumnProfile] = Field(default_factory=list)
    data_quality_issues: list[DataQualityIssue] = Field(default_factory=list)
    overall_quality_score: Optional[float] = Field(None, ge=0.0, le=1.0)
    suggested_target_variable: Optional[str] = None
    suggested_features: list[str] = Field(default_factory=list)
    temporal_columns: list[str] = Field(default_factory=list)
    categorical_columns: list[str] = Field(default_factory=list)
    numerical_columns: list[str] = Field(default_factory=list)
    summary: str = Field("", description="Agent 1 plain-language summary.")
    status: str = Field("completed", description="'completed' or 'error'.")
    error_message: Optional[str] = None