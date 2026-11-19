"""Refit the evaluated winner and predict the user's requested future date window."""
from ..tools.forecasting import forecast_future_series


def forecast_future_node(state):
    config = state.get('forecast_config') or {}
    if not config.get('forecast_start') or state.get('errors'):
        return {}
    model = state.get('comparison_results', {}).get('best_model')
    if not model or model == 'none':
        return {'errors': [*state.get('errors', []), 'No evaluated model is available for future forecasting.']}
    try:
        fitted, forecast = forecast_future_series(
            state['df'], state['time_column'], state['target_column'], config, model,
            state['parsed_a2'].evaluation_metrics.random_state or 42)
        records = [dict(item) for item in state.get('model_records', [])]
        for item in records:
            if item['name'] == model:
                score = item.get('test_metrics', {}).get('r2')
                if score is not None and score < 0:
                    forecast['notes'].append(f'The selected model has negative holdout R-squared ({score:.4g}); historical predictive performance is weak. Treat this forecast as exploratory.')
                item['pipeline'] = fitted
                item['params'] = {**item.get('params', {}), 'artifact_fit': 'all_history_after_holdout_evaluation'}
        return {'future_forecast': forecast, 'model_records': records,
                'warnings': [*state.get('warnings', []), *forecast['notes']]}
    except Exception as exc:
        return {'errors': [*state.get('errors', []), f'Future forecast: {exc}']}
