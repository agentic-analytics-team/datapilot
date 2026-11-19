"""A bounded planning fallback for explicit calendar-quarter sales requests."""
import re

from core.forecasting import requested_quarter, validate_forecast_model
from .models import AnalysisPlan


def validate_calendar_forecast_plan(plan, context):
    template = calendar_forecast_plan(context)
    if template is None:
        return
    if plan.problem_type != 'time_series_forecasting' or plan.target_variable != template.target_variable:
        raise ValueError('The requested future sales quarter requires a time_series_forecasting plan using the identified sales target.')
    training = [step for step in plan.analysis_steps if step.action.startswith('train_')]
    if len(training) != 1 or training[0].action != 'train_forecasting_model':
        raise ValueError('Use exactly one train_forecasting_model action for the requested future quarter.')
    params = training[0].parameters
    if params.get('frequency', 'D') not in {'D', 'daily'}:
        raise ValueError('Calendar-quarter sales forecasts use daily aggregation (frequency=D); monthly totals are calculated from the daily forecasts.')
    for field in ['forecast_start', 'forecast_end']:
        if params.get(field) and params[field] != template.analysis_steps[0].parameters[field]:
            raise ValueError('Forecast dates conflict with the requested calendar quarter.')
    for algorithm in plan.candidate_algorithms:
        name = re.sub(r'[^a-z0-9]+', '_', algorithm.name.lower()).strip('_')
        validate_forecast_model(name, algorithm.important_parameters)


def calendar_forecast_plan(context):
    question = context.get('business_question', '')
    period = requested_quarter(question)
    if not period or not re.search(r'\b(predict|forecast|estimate)\b', question, re.I):
        return None
    columns = {item['name'] for item in context.get('columns', []) if isinstance(item, dict) and item.get('name')}
    analysis = context.get('question_analysis') or {}
    target = analysis.get('target_variable') or context.get('suggested_target_variable')
    time_column = analysis.get('time_column')
    if not time_column:
        temporal = context.get('temporal_columns') or []
        time_column = temporal[0] if len(temporal) == 1 else None
    if target not in columns or time_column not in columns:
        return None  # Do not invent an analytical target or time column.
    numeric = set(context.get('numerical_columns') or [])
    if target not in numeric or not any(word in target.lower() for word in ['sale', 'revenue', 'quantity', 'units', 'amount']):
        return None
    return AnalysisPlan.model_validate({
        'business_objective': question, 'generation_mode': 'fallback', 'problem_type': 'time_series_forecasting',
        'target_variable': target, 'feature_columns': [time_column],
        'analytical_approach': {'primary_method': 'Daily sales forecasting with chronological holdout evaluation',
                                'justification': 'The question requests an explicitly dated future sales forecast.'},
        'preprocessing_steps': [{'step_id': 'P1', 'operation': 'parse_dates', 'columns': [time_column],
                                  'parameters': {'format': 'auto'}, 'reason': 'Use the observed transaction dates.'}],
        'analysis_steps': [{'step_id': 'A1', 'name': 'Forecast the requested calendar quarter',
                            'action': 'train_forecasting_model', 'inputs': [time_column, target], 'depends_on': ['P1'],
                            'parameters': {'time_column': time_column, 'frequency': 'D', 'aggregation': 'sum',
                                           'missing_period_policy': 'zero', 'forecast_start': period[0], 'forecast_end': period[1]},
                            'reason': 'Evaluate on historical observations, then refit on all history and forecast future dates.',
                            'expected_output': 'Dated daily forecast, monthly totals, quarter total and historical holdout metrics.'}],
        'candidate_algorithms': [{'name': name, 'purpose': 'Sales forecasting', 'reason': reason}
                                  for name, reason in [('seasonal_naive', 'Transparent weekly baseline.'),
                                                       ('holt_winters', 'Compare a trend and weekly-seasonality model.')]],
        'evaluation_strategy': {'metrics': ['mae', 'rmse', 'smape'], 'validation_method': 'Chronological holdout',
                                'selection_criteria': 'Lowest holdout MAE; refit the winner on all available history.'},
        'risks_and_assumptions': [
            {'category': 'assumption', 'description': 'Dates with no supplied transactions are treated as zero sales.',
             'mitigation': 'Confirm that the uploaded dataset is complete; forecasts describe only the supplied data.'},
            {'category': 'limitation', 'description': 'Future values are estimates; weekly patterns and historical trends may change.',
             'mitigation': 'Review holdout errors and data coverage before using the forecast.'},
            {'category': 'limitation', 'description': 'The planner used a deterministic calendar forecast plan after model-output validation failed.',
             'mitigation': 'The plan still uses the exact Agent 1 target and time columns and is validated before execution.'},
        ], 'status': 'ready'})
