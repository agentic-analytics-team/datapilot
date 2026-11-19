"""Aggregate declared sales series and forecast future dates separately from holdout evaluation."""
import numpy as np
import pandas as pd

from .time_series import fit_predict_series


def prepare_sales_series(df, time_column, target, config):
    frequency = config.get('frequency', 'D')
    frequency = {'daily': 'D', 'weekly': 'W', 'monthly': 'MS'}.get(frequency, frequency)
    if frequency not in {'D', 'W', 'MS'}:
        raise ValueError('Forecast frequency must be daily (D), weekly (W), or monthly (MS).')
    work = df[[time_column, target]].copy()
    work[time_column] = pd.to_datetime(work[time_column], errors='raise')
    work[target] = pd.to_numeric(work[target], errors='raise')
    if work.isna().any().any() or not np.isfinite(work[target].to_numpy(dtype=float)).all():
        raise ValueError('Sales-series dates and target values must be nonmissing and finite; missing recorded sales cannot be assumed zero.')
    if config.get('aggregation') != 'sum':
        raise ValueError('Transaction forecasting requires explicit aggregation=sum for the sales target.')
    series = work.set_index(time_column)[target].sort_index().resample(frequency).sum(min_count=1)
    missing = int(series.isna().sum())
    notes = []
    if missing:
        if config.get('missing_period_policy') != 'zero':
            raise ValueError('The sales series has missing periods. Specify missing_period_policy=zero only if no recorded transactions mean zero sales.')
        series = series.fillna(0)
        notes.append(f'Treated {missing} periods without supplied transactions as zero sales. Confirm the uploaded data is complete.')
    notes.append('The forecast represents only the supplied sales history; omitted transactions cannot be recovered.')
    return series.rename(target).rename_axis(time_column).reset_index(), notes


def forecast_future_series(df, time_column, target, config, model_name, random_state=42):
    frequency = config.get('frequency', 'D')
    frequency = {'daily': 'D', 'weekly': 'W', 'monthly': 'MS'}.get(frequency, frequency)
    history = df.sort_values(time_column)
    last = pd.Timestamp(history[time_column].iloc[-1])
    start, end = pd.Timestamp(config['forecast_start']), pd.Timestamp(config['forecast_end'])
    if start > end or start <= last:
        raise ValueError('The requested forecast period must start after the last observed sales period and end after its start.')
    future_dates = pd.date_range(last, end, freq=frequency)
    future_dates = future_dates[future_dates > last]
    if not len(future_dates) or len(future_dates) > 730:
        raise ValueError('Future forecasting is limited to 730 periods beyond the last observation.')
    if len(history) < 28:
        raise ValueError('At least 28 historical periods are required before producing a future sales forecast.')
    fitted, predictions, _ = fit_predict_series(model_name, history[target].to_numpy(dtype=float), len(future_dates), random_state)
    if len(predictions) != len(future_dates) or not np.isfinite(predictions).all():
        raise ValueError('The selected model did not produce a finite forecast for every future period.')
    selected = (future_dates >= start) & (future_dates <= end)
    requested = pd.DataFrame({'date': future_dates[selected], 'prediction': predictions[selected]})
    if requested.empty:
        raise ValueError('The requested date window contains no periods at the selected frequency.')
    monthly = requested.groupby(requested.date.dt.to_period('M')).prediction.sum()
    notes = ['These are model estimates, not observed future sales. Confidence intervals were not calculated.',
             'The selected model was refitted on all supplied historical periods after chronological holdout evaluation.']
    if start > future_dates[0]:
        notes.append('Intermediate future periods were forecast before selecting the requested date window.')
    if (history[target] >= 0).all() and (requested.prediction < 0).any():
        notes.append('The selected model produced negative sales estimates; review model suitability before using them.')
    return fitted, {
        'status': 'completed', 'kind': 'future_forecast', 'model': model_name,
        'target_column': target, 'frequency': frequency, 'forecast_start': start.date().isoformat(),
        'forecast_end': end.date().isoformat(), 'training_end': last.date().isoformat(),
        'period_count': len(requested), 'total_prediction': float(requested.prediction.sum()),
        'records': [{'date': row.date.date().isoformat(), 'prediction': float(row.prediction)} for row in requested.itertuples()],
        'monthly_totals': [{'month': str(month), 'prediction': float(value)} for month, value in monthly.items()],
        'notes': notes,
    }
