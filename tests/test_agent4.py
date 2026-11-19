"""Agent 4 regression tests using DataPilot's real upstream result contract."""
import copy
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from agents.agent4_report_insight.agent4 import MAX_RETRIES, _clean_json_text, generate_report, run_agent4
from agents.agent4_report_insight.evidence import prepare_evidence
from core.agent3_config import settings
from models.agent4_models import AnalyticalReport


@pytest.fixture(autouse=True)
def offline_reports(tmp_path, monkeypatch):
    monkeypatch.setenv('AGENT4_USE_LLM', 'false')
    monkeypatch.setenv('AGENT3_USE_LLM', 'false')
    monkeypatch.setattr(settings, 'OUTPUT_DIR', tmp_path/'outputs')


@pytest.fixture
def analytics():
    return {
        'eda':{}, 'statistical_results':[], 'models':[],
        'model_comparison':{'ranked_table':[], 'best_model':'none', 'justification':'No modeling requested.'},
        'visualizations':[], 'status':'completed', 'errors':[], 'warnings':[],
        'run_metadata':{'run_id':'agent4-test', 'timestamp_start':'2026-11-18T00:00:00Z',
                        'timestamp_end':'2026-11-18T00:00:01Z', 'duration_seconds':1},
        'analysis_plan':{'business_objective':'Compare revenue by region'},
        'step_results':[{'step_id':'A1', 'action':'group_aggregation', 'name':'Revenue by region', 'status':'completed',
                         'data':{'columns':['region','revenue'], 'records':[{'region':'East','revenue':450},
                                                                          {'region':'West','revenue':510}],
                                 'total_rows':2,'truncated':False}}],
    }


@pytest.fixture
def valid_report():
    return {'title':'Regional revenue report', 'executive_summary':'West revenue is 510; East revenue is 450.',
            'business_objective':'Compare revenue by region',
            'key_findings':[{'finding_id':'F1','title':'Observed regional totals',
                             'description':'West revenue is 510 and East revenue is 450.',
                             'supporting_evidence':['Regional aggregation returned the observed totals.'],
                             'evidence_ids':['A1'],'severity_or_importance':'medium'}],
            'business_insights':[{'insight_id':'I1','title':'Regional comparison',
                                  'business_impact':'Use the observed totals to guide a regional business review.',
                                  'related_findings':['F1']}],
            'recommendations':[{'recommendation_id':'R1','action':'Review regional performance before proposing changes.',
                                'priority':'medium','expected_outcome':'Better evidence for regional decisions.',
                                'timeframe':'short-term','target_stakeholder':'Sales owner'}],
            'limitations_and_caveats':['Observed totals do not identify the causes of the difference.'],
            'markdown_report':'# Unvalidated model markdown is replaced', 'status':'completed'}


def mock_llm(contents):
    llm=MagicMock()
    llm.bind.return_value=llm
    if isinstance(contents,list):
        llm.invoke.side_effect=[MagicMock(content=value) for value in contents]
    else:
        llm.invoke.return_value.content=contents
    return llm


def test_report_model_accepts_valid_report(valid_report):
    assert AnalyticalReport.model_validate(valid_report).status=='completed'


@pytest.mark.parametrize('mutation', ['status','priority','reference','duplicate','empty'])
def test_report_models_reject_invalid_content(valid_report, mutation):
    if mutation=='status': valid_report['status']='in_progress'
    if mutation=='priority': valid_report['recommendations'][0]['priority']='urgent'
    if mutation=='reference': valid_report['business_insights'][0]['related_findings']=['F99']
    if mutation=='duplicate': valid_report['key_findings'].append(valid_report['key_findings'][0])
    if mutation=='empty': valid_report['executive_summary']=' '
    with pytest.raises(ValidationError): AnalyticalReport.model_validate(valid_report)


@pytest.mark.parametrize('fenced',[False,True])
def test_generate_report_and_safe_markdown(analytics,valid_report,fenced):
    content=json.dumps(valid_report)
    if fenced: content='```json\n'+content+'\n```'
    report=generate_report(analytics,llm=mock_llm(content))
    assert report.generation_mode=='llm'
    assert '510' in report.markdown_report
    assert 'Unvalidated model markdown' not in report.markdown_report
    assert report.markdown_report.startswith('# Regional revenue report')


def test_retry_includes_validation_feedback(analytics,valid_report):
    llm=mock_llm(['not JSON', json.dumps(valid_report)])
    report=generate_report(analytics,llm=llm)
    assert report.status=='completed' and llm.invoke.call_count==2
    assert 'Validation feedback' in llm.invoke.call_args_list[1].args[0][1].content


def test_max_retries(analytics):
    llm=mock_llm('not JSON')
    with pytest.raises(RuntimeError, match=f'after {MAX_RETRIES} attempts'):
        generate_report(analytics,llm=llm)
    assert llm.invoke.call_count==MAX_RETRIES


@pytest.mark.parametrize('field', ['summary','finding','evidence','benefit','action','limitation'])
def test_unsupported_numeric_claims_are_rejected(analytics,valid_report,field):
    if field=='summary': valid_report['executive_summary']='Revenue is 999.'
    if field=='finding': valid_report['key_findings'][0]['description']='Revenue is 999.'
    if field=='evidence': valid_report['key_findings'][0]['evidence_ids']=['A999']
    if field=='benefit': valid_report['recommendations'][0]['expected_outcome']='Revenue will rise by 99%.'
    if field=='action': valid_report['recommendations'][0]['action']='Guarantee revenue of 999.'
    if field=='limitation': valid_report['limitations_and_caveats']=['Missing data represents 99% of observations.']
    with pytest.raises(RuntimeError): generate_report(analytics,llm=mock_llm(json.dumps(valid_report)))


def test_failed_steps_are_not_report_evidence(analytics):
    analytics['status']='partial'
    analytics['errors']=['A2 failed']
    analytics['step_results'].append({'step_id':'A2','action':'correlation_analysis','status':'error','data':{'value':999}})
    context=prepare_evidence(analytics)
    assert 'A2' not in context['evidence']
    assert context['analysis_status']=='partial'


def test_partial_input_cannot_be_presented_as_complete(analytics,valid_report):
    analytics['status']='partial'
    analytics['errors']=['A2 failed']
    report=generate_report(analytics,llm=mock_llm(json.dumps(valid_report)))
    assert report.status=='partial'
    assert any('partial' in message for message in report.limitations_and_caveats)
    assert any('A2 failed' in message for message in report.limitations_and_caveats)


def test_shared_groq_and_node_outputs(analytics,valid_report,monkeypatch):
    monkeypatch.setenv('AGENT4_USE_LLM','true')
    llm=mock_llm(json.dumps(valid_report))
    with patch('core.llm_config.get_groq_llm',return_value=llm) as get_model:
        result=run_agent4({'analysis_results':analytics,'business_question':'Compare revenue by region'})
    get_model.assert_called_once_with(temperature=0)
    assert result['report_results']['generation_mode']=='llm'
    assert result['report'].startswith('# Regional revenue report')
    assert Path(result['report_results']['artifacts']['markdown_path']).is_file()
    assert Path(result['report_results']['artifacts']['json_path']).is_file()
    assert 'errors' not in result


def test_missing_or_failed_analytics_skip_reporting():
    for state in [{},{'analysis_results':{'status':'error'}},{'analysis_results':{'status':'skipped'}}]:
        with patch('core.llm_config.get_groq_llm') as get_model:
            assert run_agent4(state)['report_results']['status']=='skipped'
        get_model.assert_not_called()


def test_invalid_native_contract_is_rejected():
    result=run_agent4({'analysis_results':{'status':'completed','invented':True}})
    assert result['report_results']['status']=='error'
    assert result['errors']


def test_offline_report_uses_actual_computed_values(analytics):
    original=copy.deepcopy(analytics)
    with patch('core.llm_config.get_groq_llm') as get_model:
        result=run_agent4({'analysis_results':analytics})
    get_model.assert_not_called()
    assert result['report_results']['generation_mode']=='deterministic'
    assert '510' in result['report'] and '450' in result['report']
    assert analytics==original


def test_model_metrics_are_reported_from_native_model_results(analytics):
    analytics['models']=[{'name':'random_forest','test_metrics':{'roc_auc':0.87,'accuracy':0.91},
                           'cv_scores':{'roc_auc':0.84},'feature_importance':{'spend':0.6}}]
    result=run_agent4({'analysis_results':analytics})
    assert result['report_results']['status']=='completed'
    assert 'roc_auc' in result['report'] and '0.87' in result['report']
    assert result['report_results']['key_findings'][0]['evidence_ids']==['model_1']


def test_llm_failure_returns_labeled_computed_summary(analytics):
    with patch('agents.agent4_report_insight.agent4.generate_report',side_effect=RuntimeError('Report API failed')):
        result=run_agent4({'analysis_results':analytics})
    assert result['report_results']['status']=='completed'
    assert result['report_results']['generation_mode']=='deterministic'
    assert result['report_results']['warnings']
    assert 'errors' not in result


def test_partial_report_preserves_existing_errors(analytics):
    analytics['status']='partial'
    analytics['errors']=['A2 failed']
    state={'analysis_results':analytics,'errors':['A2 failed']}
    result=run_agent4(state)
    assert result['report_results']['status']=='partial'
    assert state['errors']==['A2 failed']


def test_invalid_run_id_cannot_write_outside_outputs(analytics):
    result=run_agent4({'analysis_results':analytics,'run_id':'../outside'})
    assert result['report_results']['status']=='error'
    assert not (settings.OUTPUT_DIR.parent/'outside').exists()


@pytest.mark.parametrize('content',['[]','```json','```json\n{}'])
def test_json_parser_rejects_non_objects_and_incomplete_fences(content):
    with pytest.raises((ValueError,json.JSONDecodeError)): _clean_json_text(content)


def test_frontend_report_sections_and_downloads(analytics):
    from streamlit.testing.v1 import AppTest
    report=run_agent4({'analysis_results':analytics})['report_results']
    app=AppTest.from_string('import streamlit as st\nfrom frontend.agent4_results import render_agent4_results\nrender_agent4_results(st.session_state.report)')
    app.session_state['report']=report
    app.run(timeout=30)
    assert not app.exception
    assert any('Agent 4' in h.value for h in app.header)
    assert any('Key findings' in h.value for h in app.subheader)
    assert len(app.get('download_button'))==2
    app.run(timeout=30)
    assert not app.exception


def test_full_four_agent_graph_and_frontend(tmp_path):
    from agents.agent2_analysis_planning.models import AnalysisPlan
    from graph import build_datapilot_graph
    from streamlit.testing.v1 import AppTest
    from unittest.mock import Mock
    from tests.test_agent3 import make_plan
    import pandas as pd
    path=tmp_path/'data.csv'
    df=pd.DataFrame({'region':['East','West','East','West'], 'revenue':[200.0,210.0,250.0,300.0]})
    df.to_csv(path,index=False)
    plan=make_plan()
    plan['feature_columns']=['region','revenue']
    understanding={'business_objective':'Compare revenue by region','target_variable':None,
                   'problem_type':'descriptive','relevant_features':['region','revenue'],
                   'analysis_focus':[],'assumptions':[],'ambiguities':[]}
    with patch('agents.agent1_business_data.agent.analyze_business_question',return_value=Mock(model_dump=lambda:understanding)), \
         patch('agents.agent2_analysis_planning.agent2.generate_analysis_plan',return_value=AnalysisPlan.model_validate(plan)):
        result=build_datapilot_graph().invoke({'file_path':str(path),'business_question':'Compare revenue by region'})
    assert result['analysis_results']['status']=='completed'
    assert result['report_results']['status']=='completed'
    assert '510' in result['report']
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'frontend'/'app.py'),default_timeout=60).run()
    app.file_uploader[0].upload('data.csv',df.to_csv(index=False).encode()).run()
    app.text_area[0].set_value('Compare revenue by region').run()
    with patch('main.run_datapilot',return_value=result):
        app.button(key='analyze_dataset').click().run(timeout=60)
    assert not app.exception and not app.error
    assert any('Agent 4' in h.value for h in app.header)
    app.run(timeout=60)
    assert not app.exception
    assert app.session_state['datapilot_final_state']['report_results']['status']=='completed'
