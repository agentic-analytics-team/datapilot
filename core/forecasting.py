"""Resolve an explicitly requested calendar quarter without guessing dates."""
import calendar
from datetime import date
import re
from typing import Any


def validate_forecast_model(name: str, parameters: dict):
    defaults: dict[str, dict[str, Any]] = {
        'seasonal_naive': {'period': 7, 'seasonal_periods': 7},
        'holt_winters': {'period': 7, 'seasonal_periods': 7, 'trend': 'add', 'seasonal': 'add'},
        'sarimax': {'order': [1, 0, 1], 'seasonal_order': [1, 0, 0, 7],
                    'enforce_stationarity': False, 'enforce_invertibility': False},
        'gradient_boosting': {'lags': [1, 7, 14, 28], 'n_estimators': 100, 'max_depth': 3},
    }
    if name not in defaults:
        raise ValueError(f'Unsupported forecasting algorithm: {name}.')
    if any(key not in defaults[name] or value != defaults[name][key] for key, value in parameters.items()):
        raise ValueError(f'Unsupported parameters for {name}; forecasting currently uses its documented default configuration.')


def requested_quarter(question: str) -> tuple[str, str] | None:
    text = question.lower()
    years = set(re.findall(r'\b(20\d{2})\b', text))
    names = {'first': 1, 'second': 2, 'third': 3, 'fourth': 4,
             '1st': 1, '2nd': 2, '3rd': 3, '4th': 4}
    quarters = {int(q) for q in re.findall(r'\bq([1-4])\b', text)}
    for token in re.findall(r'\b(first|second|third|fourth|1st|2nd|3rd|4th|[1-4])\s+quarter\b', text):
        quarters.add(names.get(token, int(token) if token.isdigit() else 0))
    if len(years) != 1 or len(quarters) != 1:
        return None
    year, quarter = int(next(iter(years))), next(iter(quarters))
    month = 3 * (quarter - 1) + 1
    return date(year, month, 1).isoformat(), date(year, month + 2, calendar.monthrange(year, month + 2)[1]).isoformat()
