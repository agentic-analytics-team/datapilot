"""Render structured reports and provide a local summary when LLM reporting fails."""
import json
from numbers import Real

from agents.agent3_analytics_ml.capabilities import PREPROCESSING_OPERATIONS
from models.agent4_models import AnalyticalReport, BusinessInsight, KeyFinding, ActionableRecommendation


def render_markdown(report: AnalyticalReport) -> str:
    lines = [f'# {report.title}', '', f'Status: {report.status}', '', '## Business objective',
             report.business_objective, '', '## Executive summary', report.executive_summary, '', '## Key findings']
    for finding in report.key_findings:
        lines.extend(['', f'### {finding.finding_id}: {finding.title}', finding.description])
        lines.extend(f'- {item}' for item in finding.supporting_evidence)
        lines.append('Evidence: ' + ', '.join(finding.evidence_ids))
    lines.extend(['', '## Business insights'])
    for insight in report.business_insights:
        lines.extend(['', f'### {insight.title}', insight.business_impact,
                      'Related findings: ' + ', '.join(insight.related_findings)])
    lines.extend(['', '## Proposed recommendations'])
    for recommendation in report.recommendations:
        lines.extend(['', f'### {recommendation.action}',
                      f'- Priority: {recommendation.priority}',
                      f'- Owner: {recommendation.target_stakeholder}',
                      f'- Timeframe: {recommendation.timeframe}',
                      f'- Expected outcome: {recommendation.expected_outcome}'])
    lines.extend(['', '## Limitations and caveats'])
    lines.extend(f'- {item}' for item in report.limitations_and_caveats)
    return '\n'.join(lines) + '\n'


def _display(value):
    if isinstance(value, Real) and not isinstance(value, bool):
        return format(value, '.6g')
    return str(value)


def _describe(source):
    data = source.get('data', source)
    if data.get('kind') == 'future_forecast':
        return [f"Estimated {data['target_column']} total for {data['forecast_start']} to {data['forecast_end']}: {_display(data['total_prediction'])}. Model: {data['model']}.",
                *[f"Estimated total for {row['month']}: {_display(row['prediction'])}." for row in data['monthly_totals']],
                'These are forecast point estimates, not observed future sales.']
    if 'pairs' in data:
        return [f"{row['column_1']} and {row['column_2']}: {data.get('method', 'computed')} correlation "
                f"coefficient {_display(row['coefficient'])}, p-value {_display(row['p_value'])}, paired observations {_display(row['n'])}."
                for row in data['pairs'][:10]]
    if 'records' in data:
        details = ['; '.join(f'{key}: {_display(value)}' for key, value in row.items()) for row in data['records'][:10]]
        if data.get('truncated') or data.get('report_rows_omitted') or data.get('total_rows', 0) > 10:
            details.append('Selected result rows are shown; review the analysis tables for the remaining rows.')
        return details
    if 'test' in data and 'p_value' in data:
        return [f"{data['test']}: statistic={data['statistic']}, p_value={data['p_value']}.", data['conclusion']]
    if 'test_metrics' in data:
        return [f"{data.get('name', 'Model')} holdout metrics: " + json.dumps(data['test_metrics'])]
    if data.get('summary_stats'):
        return [f'{column}: ' + json.dumps(values) for column, values in list(data['summary_stats'].items())[:5]]
    return [json.dumps(data, ensure_ascii=False)]


def deterministic_report(context) -> AnalyticalReport:
    findings: list[KeyFinding] = []
    def priority(item):
        source = item[1]
        action = source.get('action', '')
        if source.get('kind') == 'future_forecast':
            return -1
        if action == 'correlation_analysis' or 'test_metrics' in source:
            return 0
        if 'p_value' in source or action in {'anova_test', 'hypothesis_test', 'chi_square_test', 't_test'}:
            return 1
        if action in {'group_aggregation', 'trend_analysis', 'segmentation_analysis'}:
            return 2
        return 3
    for key, source in sorted(context['evidence'].items(), key=priority):
        if source.get('action') in PREPROCESSING_OPERATIONS or 'visualization' in source.get('data', {}):
            continue
        details = _describe(source)
        findings.append(KeyFinding(finding_id=f'F{len(findings)+1}',
                                   title=source.get('name', source.get('test', 'Descriptive statistics' if key == 'eda' else key)),
                                   description='Computed evidence: ' + details[0],
                                   supporting_evidence=details[1:], evidence_ids=[key]))
        if len(findings) == 10:
            break
    if not findings:
        key = next(iter(context['evidence']))
        findings = [KeyFinding(finding_id='F1', title='Limited analytical evidence',
                              description='Only execution information is available; further analysis is needed to answer the business question.',
                              evidence_ids=[key])]
    partial = context['analysis_status'] == 'partial'
    summary = ('The analysis is partial; use only the completed findings below. ' if partial else 'The completed analysis provides the evidence summarized below. ')
    summary += findings[0].description
    report = AnalyticalReport(
        title='DataPilot business analysis report', executive_summary=summary,
        business_objective=context['business_objective'], key_findings=findings,
        business_insights=[BusinessInsight(insight_id='I1', title='Evidence for business review',
                                          business_impact='Use the observed results to guide a business review. The data alone does not establish why an association occurs.',
                                          related_findings=[findings[0].finding_id])],
        recommendations=[ActionableRecommendation(
            recommendation_id='R1', action='Review the observed findings with the business owner and validate proposed changes before rollout.',
            expected_outcome='A decision supported by the available evidence, with assumptions documented.',
            target_stakeholder='Business owner and analytics team')],
        limitations_and_caveats=context['limitations'], status='partial' if partial else 'completed',
        generation_mode='deterministic')
    report.markdown_report = render_markdown(report)
    return report
