"""Forecast holdout periods using training history and computed metrics only."""
from __future__ import annotations
import time
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from ..registry.metrics import compute_metric


class SeasonalNaiveModel:
    def __init__(self, period=7):
        self.period = period
        self.last_season = None

    def fit(self, y):
        self.last_season = np.asarray(y[-self.period:])
        if not len(self.last_season):
            raise ValueError('Seasonal naive requires training observations.')
        return self

    def predict(self, horizon):
        return np.resize(self.last_season, horizon)


def run_time_series_forecasts(train_df, test_df, target_col, exog_cols,
                              horizon=90, random_state=42, algorithms=None, warnings=None):
    warnings = warnings if warnings is not None else []
    y_train = train_df[target_col].to_numpy(dtype=float)
    y_test = test_df[target_col].to_numpy(dtype=float)
    if not np.isfinite(y_train).all() or not np.isfinite(y_test).all():
        raise ValueError('Forecast targets must be finite numeric values.')
    if horizon != len(y_test):
        raise ValueError('Forecast horizon must match the holdout length.')
    models, predictions = [], {}
    metric_names = ['mape', 'rmse', 'mae', 'smape', 'r2']
    if np.any(y_test == 0):
        metric_names.remove('mape')
        warnings.append('MAPE was not calculated because the historical holdout contains zero sales. Review MAE and RMSE instead.')
    requested = algorithms or ['seasonal_naive', 'holt_winters', 'sarimax', 'gradient_boosting']
    for name in requested:
        started = time.perf_counter()
        try:
            fitted, pred, params = fit_predict_series(name, y_train, horizon, random_state)
            pred = np.asarray(pred, dtype=float)
            metrics = {m: compute_metric(m, y_test, pred) for m in metric_names}
            metrics = {m: v for m, v in metrics.items() if v is not None and np.isfinite(v)}
            if not metrics:
                raise ValueError('No finite forecasting metrics could be computed.')
            predictions[name] = pred
            models.append({'name': name, 'params': params, 'test_metrics': metrics,
                           'cv_scores': {}, 'train_time_s': time.perf_counter()-started,
                           'pipeline': fitted, 'role': 'baseline' if name == 'seasonal_naive' else 'candidate'})
        except Exception as exc:
            warnings.append(f'Forecast model {name!r} failed: {exc}')
    return models, predictions


def fit_predict_series(name, y_train, horizon, random_state=42):
    params = {}
    if name == 'seasonal_naive':
        fitted = SeasonalNaiveModel().fit(y_train)
        pred = fitted.predict(horizon)
        params = {'period': 7}
    elif name == 'holt_winters':
        fitted = ExponentialSmoothing(y_train, seasonal_periods=7, trend='add', seasonal='add').fit()
        pred = fitted.forecast(horizon)
        params = {'period': 7}
    elif name == 'sarimax':
        fitted = SARIMAX(y_train, order=(1, 0, 1), seasonal_order=(1, 0, 0, 7),
                         enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
        pred = fitted.forecast(horizon)
        params = {'order': [1, 0, 1], 'seasonal_order': [1, 0, 0, 7]}
    elif name == 'gradient_boosting':
        lags = [1, 7, 14, 28]
        if len(y_train) <= max(lags):
            raise ValueError('Lag forecasting requires more than 28 training rows.')
        X = np.asarray([[y_train[i-lag] for lag in lags] for i in range(max(lags), len(y_train))])
        fitted = GradientBoostingRegressor(random_state=random_state).fit(X, y_train[max(lags):])
        history, pred = list(y_train), []
        for _ in range(horizon):
            value = float(fitted.predict([[history[-lag] for lag in lags]])[0])
            pred.append(value)
            history.append(value)
        params = {'lags': lags, 'recursive': True}
    else:
        raise NotImplementedError(f'Unsupported forecasting algorithm {name!r}.')
    return fitted, np.asarray(pred, dtype=float), params
