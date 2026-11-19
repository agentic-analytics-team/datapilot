"""Malformed planner responses and genuine future-quarter forecasts."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

from agents.agent2_analysis_planning.agent2 import generate_analysis_plan
from agents.agent2_analysis_planning.forecasting import calendar_forecast_plan
from agents.agent3_analytics_ml.agent import run_agent3
from agents.agent3_analytics_ml.tools.forecasting import prepare_sales_series, forecast_future_series
from core.agent3_config import settings
from core.forecasting import requested_quarter


class PlannerClient:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.bind_calls = []
        self.prompts = []

    def bind(self, **kwargs):
        self.bind_calls.append(kwargs)
        return self

    def invoke(self, messages):
        self.prompts.append(messages)
        response = next(self.responses)
        return response if not isinstance(response, str) else SimpleNamespace(content=response, response_metadata={'finish_reason': 'stop'})


@pytest.fixture(autouse=True)
def offline(tmp_path, monkeypatch):
    monkeypatch.setenv('AGENT4_USE_LLM', 'false')
    monkeypatch.setenv('AGENT3_USE_LLM', 'false')
    monkeypatch.setattr(settings, 'OUTPUT_DIR', tmp_path / 'outputs')


@pytest.fixture
def context():
    return {'business_question': 'By analyzing the given dataset, predict the sales for 2026 first quarter',
            'business_objective': 'Forecast sales', 'columns': [{'name': 'Order_Date'}, {'name': 'Revenue_INR'}],
            'numerical_columns': ['Revenue_INR'], 'temporal_columns': ['Order_Date'],
            'question_analysis': {'target_variable': 'Revenue_INR', 'time_column': 'Order_Date'}}


@pytest.mark.parametrize('question,period', [
    ('Predict sales for 2026 first quarter', ('2026-01-01', '2026-03-31')),
    ('Forecast Q2 2026', ('2026-04-01', '2026-06-30')),
    ('Estimate fourth quarter 2028 sales', ('2028-10-01', '2028-12-31')),
    ('Forecast Q1 2028', ('2028-01-01', '2028-03-31')),
    ('Compare Q1 2025 and Q2 2026', None), ('Forecast next quarter', None),
])
def test_explicit_calendar_quarter(question, period):
    assert requested_quarter(question) == period


def test_malformed_json_uses_a_validated_forecasting_plan(context):
    client = PlannerClient(['{"analysis_steps": [broken JSON}'] * 3)
    plan = generate_analysis_plan(context, llm=client)
    assert plan.status == 'ready' and plan.problem_type == 'time_series_forecasting'
    assert plan.analysis_steps[0].parameters['forecast_start'] == '2026-01-01'
    assert plan.analysis_steps[0].parameters['forecast_end'] == '2026-03-31'
    assert len(client.bind_calls) == 3
    assert all(call['response_format'] == {'type': 'json_object'} for call in client.bind_calls)


def test_json_mode_and_truncation_feedback(context):
    plan = calendar_forecast_plan(context)
    raw = plan.model_dump_json()
    client = PlannerClient([SimpleNamespace(content=raw, response_metadata={'finish_reason': 'length'}), raw])
    result = generate_analysis_plan(context, llm=client)
    assert result.status == 'ready'
    assert len(client.prompts) == 2
    assert 'truncated' in client.prompts[1][1].content.lower()


def test_valid_json_with_an_unsupported_forecast_model_uses_executable_fallback(context):
    invalid = calendar_forecast_plan(context).model_dump()
    invalid['candidate_algorithms'][0]['name'] = 'unsupported_forecaster'
    result = generate_analysis_plan(context, llm=PlannerClient([json.dumps(invalid)] * 3))
    assert [model.name for model in result.candidate_algorithms] == ['seasonal_naive', 'holt_winters']


def test_fallback_does_not_guess_missing_target_or_repair_descriptive_plans(context):
    context['question_analysis']['target_variable'] = None
    with pytest.raises(RuntimeError):
        generate_analysis_plan(context, llm=PlannerClient(['invalid'] * 3))
    context['business_question'] = 'Compare regional sales'
    with pytest.raises(RuntimeError):
        generate_analysis_plan(context, llm=PlannerClient(['invalid'] * 3))


def test_transaction_aggregation_and_explicit_zero_day_assumption():
    df = pd.DataFrame({'date': ['2025-01-01', '2025-01-01', '2025-01-03'], 'sales': [5., 7., 9.]})
    series, notes = prepare_sales_series(df, 'date', 'sales', {'frequency': 'D', 'aggregation': 'sum', 'missing_period_policy': 'zero'})
    assert series.sales.tolist() == [12, 0, 9]
    assert any('zero sales' in note for note in notes)
    with pytest.raises(ValueError, match='missing periods'):
        prepare_sales_series(df, 'date', 'sales', {'frequency': 'D', 'aggregation': 'sum'})
    df.loc[0, 'sales'] = np.nan
    with pytest.raises(ValueError, match='nonmissing'):
        prepare_sales_series(df, 'date', 'sales', {'frequency': 'D', 'aggregation': 'sum', 'missing_period_policy': 'zero'})


def test_future_quarter_refits_all_history_and_keeps_holdout_metrics(context):
    df = pd.DataFrame({'Order_Date': pd.date_range('2025-01-01', '2025-12-31'), 'Revenue_INR': [10.] * 335 + [100.] * 30})
    plan = calendar_forecast_plan(context)
    plan.candidate_algorithms = plan.candidate_algorithms[:1]
    result = run_agent3({'dataset': df, 'business_question': context['business_question'], 'analysis_plan': plan.model_dump()})
    assert not result.get('errors'), result
    output = result['analysis_results']
    forecast = output['future_forecast']
    assert forecast['training_end'] == '2025-12-31'
    assert forecast['period_count'] == 90
    assert forecast['records'][0]['date'] == '2026-01-01'
    assert forecast['records'][-1]['date'] == '2026-03-31'
    assert {row['prediction'] for row in forecast['records']} == {100.}
    assert forecast['total_prediction'] == 9000
    assert [row['prediction'] for row in forecast['monthly_totals']] == [3100, 2800, 3100]
    assert output['models'][0]['test_metrics']['mae'] > 0
    assert any('predictive performance is weak' in note for note in forecast['notes'])
    assert pd.read_csv(forecast['path']).columns.tolist() == ['date', 'prediction']
    assert 'actual' in pd.read_csv(output['predictions']['path']).columns


def test_zero_sales_use_mae_instead_of_an_invalid_mape_ranking(context):
    df = pd.DataFrame({'Order_Date': pd.date_range('2025-01-01', '2025-12-31'),
                       'Revenue_INR': np.resize([0., 10., 20., 30., 40., 50., 60.], 365)})
    plan = calendar_forecast_plan(context)
    plan.candidate_algorithms = plan.candidate_algorithms[:1]
    plan.evaluation_strategy.metrics = ['mape', 'mae']
    result = run_agent3({'dataset': df, 'business_question': context['business_question'], 'analysis_plan': plan.model_dump()})
    assert not result.get('errors'), result
    output = result['analysis_results']
    assert output['model_comparison']['ranked_table'][0]['primary_metric'] == 'mae'
    assert 'mape' not in output['models'][0]['test_metrics']
    assert any('ranked by MAE instead' in message for message in output['warnings'])


def test_requested_window_after_a_gap_is_selected_only():
    df = pd.DataFrame({'date': pd.date_range('2025-01-01', '2025-12-31'), 'sales': [10.] * 365})
    _, result = forecast_future_series(df, 'date', 'sales', {'frequency': 'D', 'forecast_start': '2026-04-01', 'forecast_end': '2026-06-30'}, 'seasonal_naive')
    assert result['period_count'] == 91
    assert result['records'][0]['date'] == '2026-04-01'
    assert result['total_prediction'] == 910
    with pytest.raises(ValueError, match='start after'):
        forecast_future_series(df, 'date', 'sales', {'frequency': 'D', 'forecast_start': '2025-01-01', 'forecast_end': '2025-03-31'}, 'seasonal_naive')


def test_full_graph_survives_bad_plan_json_and_reports_the_future_forecast(tmp_path):
    from graph import build_datapilot_graph
    df = pd.DataFrame({'Order_Date': pd.date_range('2025-01-01', '2025-12-31'), 'Revenue_INR': [100.] * 365})
    path = tmp_path / 'sales.csv'
    df.to_csv(path, index=False)
    understanding = {'business_objective': 'Forecast Q1 2026 sales', 'problem_type': 'predictive_analysis',
                     'target_variable': 'Revenue_INR', 'time_column': 'Order_Date', 'relevant_features': ['Order_Date'],
                     'analysis_focus': [], 'assumptions': [], 'ambiguities': []}
    client = PlannerClient(['malformed JSON'] * 3)
    with patch('agents.agent1_business_data.agent.analyze_business_question', return_value=Mock(model_dump=lambda: understanding)), \
         patch('core.llm_config.get_groq_llm', return_value=client):
        result = build_datapilot_graph().invoke({'file_path': str(path), 'business_question': 'Predict sales for 2026 first quarter'})
    assert not result.get('errors'), result
    assert result['analysis_results']['future_forecast']['period_count'] == 90
    assert result['report_results']['status'] == 'completed'
    assert result['report_results']['key_findings'][0]['evidence_ids'] == ['future_forecast']
    assert '2026-03-31' in result['report']
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_string('import streamlit as st\nfrom frontend.agent3_results import render_agent3_results\nfrom frontend.agent4_results import render_agent4_results\nrender_agent3_results(st.session_state.analytics)\nrender_agent4_results(st.session_state.report)')
    app.session_state['analytics'] = result['analysis_results']
    app.session_state['report'] = result['report_results']
    app.run(timeout=30)
    assert not app.exception and not app.error
    assert any('Forecast for the requested period' in item.value for item in app.subheader)
    assert any(item.proto.label == 'Download future forecast' for item in app.get('download_button'))
