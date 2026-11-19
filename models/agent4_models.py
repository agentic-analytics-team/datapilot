"""Validated report and insight contracts for DataPilot Agent 4."""
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ReportModel(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra='forbid')


class KeyFinding(ReportModel):
    finding_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    description: str = Field(min_length=1)
    supporting_evidence: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    severity_or_importance: Literal['high', 'medium', 'low'] = 'medium'


class BusinessInsight(ReportModel):
    insight_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    business_impact: str = Field(min_length=1)
    related_findings: list[str] = Field(default_factory=list)


class ActionableRecommendation(ReportModel):
    recommendation_id: str = Field(min_length=1)
    action: str = Field(min_length=1)
    priority: Literal['high', 'medium', 'low'] = 'medium'
    expected_outcome: str = Field(min_length=1)
    timeframe: Literal['immediate', 'short-term', 'long-term'] = 'short-term'
    target_stakeholder: str = 'Business owner'


class AnalyticalReport(ReportModel):
    title: str = Field(min_length=1)
    executive_summary: str = Field(min_length=1)
    business_objective: str = Field(min_length=1)
    key_findings: list[KeyFinding] = Field(default_factory=list)
    business_insights: list[BusinessInsight] = Field(default_factory=list)
    recommendations: list[ActionableRecommendation] = Field(default_factory=list)
    limitations_and_caveats: list[str] = Field(default_factory=list)
    markdown_report: str = ''
    status: Literal['completed', 'partial', 'error'] = 'completed'
    error_message: str | None = None
    generation_mode: Literal['llm', 'deterministic'] = 'llm'
    warnings: list[str] = Field(default_factory=list)
    artifacts: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode='after')
    def validate_references(self):
        for items, name in [(self.key_findings, 'finding_id'), (self.business_insights, 'insight_id'),
                            (self.recommendations, 'recommendation_id')]:
            ids = [getattr(item, name) for item in items]
            if len(ids) != len(set(ids)):
                raise ValueError(f'{name} values must be unique.')
        known = {f.finding_id for f in self.key_findings}
        for insight in self.business_insights:
            if not insight.related_findings or set(insight.related_findings) - known:
                raise ValueError('Each insight must reference existing findings.')
        return self
