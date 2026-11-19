from typing import List, Optional
from pydantic import BaseModel


class ColumnProfile(BaseModel):
    name: str
    data_type: str

    missing_count: int
    missing_percentage: float

    unique_count: int

    is_numeric: bool
    is_categorical: bool
    is_datetime: bool


class DataQualityIssue(BaseModel):
    column: Optional[str] = None
    issue_type: str
    description: str
    severity: str


class BusinessUnderstanding(BaseModel):
    business_objective: str

    target_variable: Optional[str] = None

    relevant_features: List[str] = []

    problem_type: str

    time_column: Optional[str] = None

    analysis_focus: List[str] = []

    assumptions: List[str] = []

    ambiguities: List[str] = []


class DatasetSummary(BaseModel):
    rows: int
    columns: int

    numeric_columns: List[str] = []
    categorical_columns: List[str] = []
    datetime_columns: List[str] = []


class Agent1Output(BaseModel):
    dataset_summary: DatasetSummary

    columns: List[ColumnProfile]

    quality_issues: List[DataQualityIssue]

    business_understanding: BusinessUnderstanding