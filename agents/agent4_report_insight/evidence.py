"""Select computed evidence and reject unsupported quantitative report claims."""
from __future__ import annotations

import math
import re
from typing import Any

from models.agent3_models import AnalyticsResults, convert_numpy_types
from models.agent4_models import AnalyticalReport

_NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?\s*(?:%|[kKmMbB](?!\w))?")


def _numbers(text: str):
    for match in _NUMBER.finditer(text):
        token = match.group().strip().replace(',', '')
        suffix = token[-1] if token[-1] in '%kKmMbB' else ''
        value = float(token[:-1] if suffix else token)
        if suffix == '%':
            yield (value, value / 100)
        else:
            yield (value * {'k': 1e3, 'm': 1e6, 'b': 1e9}.get(suffix.lower(), 1),)


def _source_numbers(value: Any) -> list[float]:
    if isinstance(value, bool) or value is None:
        return []
    if isinstance(value, (int, float)):
        return [float(value)] if math.isfinite(value) else []
    if isinstance(value, str):
        return [v for candidates in _numbers(value) for v in candidates if math.isfinite(v)]
    if isinstance(value, dict):
        return [v for item in value.values() for v in _source_numbers(item)]
    if isinstance(value, list):
        return [v for item in value for v in _source_numbers(item)]
    return []


def _compact(value):
    """Keep bounded evidence; make omitted rows explicit rather than invent totals."""
    if isinstance(value, list):
        selected = [_compact(item) for item in value[:30]]
        return selected
    if isinstance(value, dict):
        result = {str(k): _compact(v) for k, v in value.items()
                  if k not in {'path', 'artifact_path', 'predictions', 'analysis_plan', 'run_metadata'}}
        if isinstance(value.get('records'), list) and len(value['records']) > 30:
            result['report_rows_omitted'] = len(value['records']) - 30
        return result
    return value


def prepare_evidence(agent3_output: dict[str, Any], business_objective: str = '') -> dict[str, Any]:
    """Use the actual Agent 3 contract; never overwrite it with a duplicate schema."""
    analytics = AnalyticsResults.model_validate(agent3_output).model_dump()
    if analytics['status'] not in {'completed', 'partial'}:
        raise ValueError('Agent 3 must supply completed or partial analytical results.')
    plan = analytics.get('analysis_plan') or {}
    objective = business_objective.strip() or plan.get('business_objective') or 'Analyze the supplied results'
    evidence = {}
    for step in analytics.get('step_results', []):
        if step.get('status') == 'completed' and step.get('data'):
            evidence[step['step_id']] = {'name': step.get('name', step['action']),
                                         'action': step['action'], 'data': _compact(step['data'])}
    for index, item in enumerate(analytics.get('statistical_results', []), 1):
        evidence[f'statistic_{index}'] = item
    for index, model in enumerate(analytics.get('models', []), 1):
        evidence[f'model_{index}'] = _compact(model)
    if analytics.get('eda'):
        evidence['eda'] = _compact(analytics['eda'])
    if analytics.get('future_forecast'):
        evidence['future_forecast'] = _compact(analytics['future_forecast'])
    if not evidence:
        raise ValueError('No computed evidence is available for reporting.')
    limitations = list(analytics.get('warnings', []))
    limitations.extend(analytics.get('errors', []))
    if analytics['status'] == 'partial' or analytics.get('errors'):
        limitations.insert(0, 'The analysis is partial. Failed and blocked steps do not support findings.')
    limitations.append('Observed associations do not establish causation. Statistical assumptions require domain review.')
    return convert_numpy_types({'business_objective': objective,
                                'analysis_status': 'partial' if analytics.get('errors') else analytics['status'],
                                'evidence': evidence, 'limitations': list(dict.fromkeys(limitations))})


def validate_report_evidence(report: AnalyticalReport, context: dict[str, Any]):
    evidence = context['evidence']
    if not report.key_findings:
        raise ValueError('A completed report must include evidence-backed findings.')
    def check(text, source):
        available = _source_numbers(source)
        for candidates in _numbers(text):
            if not any(math.isclose(value, actual, rel_tol=0.005, abs_tol=0)
                       for value in candidates for actual in available):
                raise ValueError(f'Report contains an unsupported numeric claim: {candidates[0]}')
    factual_context = {'business_objective': context['business_objective'], 'evidence': evidence}
    check(report.executive_summary, factual_context)
    check(report.title, factual_context)
    for finding in report.key_findings:
        if not finding.evidence_ids or set(finding.evidence_ids) - set(evidence):
            raise ValueError(f'Finding {finding.finding_id} must reference valid evidence_ids.')
        selected = [evidence[key] for key in finding.evidence_ids]
        check(' '.join([finding.title, finding.description, *finding.supporting_evidence]), selected)
    findings = {f.finding_id: f for f in report.key_findings}
    for insight in report.business_insights:
        selected = [evidence[key] for fid in insight.related_findings for key in findings[fid].evidence_ids]
        check(insight.title + ' ' + insight.business_impact, selected)
    for recommendation in report.recommendations:
        check(recommendation.action + ' ' + recommendation.expected_outcome, factual_context)
    for limitation in report.limitations_and_caveats:
        check(limitation, context)
