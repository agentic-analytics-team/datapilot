"""Contracts and adversarial cases motivated by the supplied architecture report."""
import copy
from unittest.mock import Mock, patch
import pandas as pd
import pytest
from core.query_intent import parse_intent
from core.plan_contracts import imputation_strategy, validate_execution_contracts
from core.routing import route_after_agent1, route_after_agent2, route_after_agent3
from agents.agent2_analysis_planning.models import AnalysisPlan
from agents.agent2_analysis_planning.agent2 import generate_analysis_plan
from agents.agent5_memory_qa.agent import run_agent5, ask_agent5


def test_combined_imputation_alias_is_explicitly_normalized():
    assert imputation_strategy("mode_for_categorical, median_for_numeric") == "median_for_numeric_mode_for_categorical"
    with pytest.raises(ValueError): imputation_strategy("silently invent values")


def test_ready_empty_plan_is_not_executable():
    plan=AnalysisPlan(business_objective="Analyze",problem_type="descriptive",
                      analytical_approach={"primary_method":"Statistics","justification":"Inspect data"})
    with pytest.raises(ValueError,match="executable"):
        validate_execution_contracts(plan)


def test_structured_contact_redaction_preserves_analytical_totals():
    from agents.agent5_memory_qa.ingest.sanitize import sanitize_dict_strings
    result=sanitize_dict_strings({"Phone_Number":9876543210,"Revenue":1634719.34,"total_tokens":300,"api_key":"private"})
    assert result["Phone_Number"]=="[REDACTED_CONTACT]" and result["api_key"]=="[REDACTED_SECRET]"
    assert result["Revenue"]==1634719.34 and result["total_tokens"]==300


def test_preprocessing_metadata_cannot_be_used_as_a_table():
    from tests.test_agent3 import make_plan
    raw = make_plan()
    raw["preprocessing_steps"] = [{"step_id":"P1","operation":"correct_dtypes","columns":["region"],"reason":"Types"}]
    raw["analysis_steps"][0].update(inputs=["P1"],depends_on=["P1"])
    with pytest.raises(ValueError, match="depends_on"):
        validate_execution_contracts(AnalysisPlan.model_validate(raw))


def test_fast_interpretation_never_discards_time_filters_or_requested_model_constraints():
    schema=[{"name":"Revenue"},{"name":"Region"},{"name":"Spend"}]
    assert parse_intent("Calculate Revenue by Region for Q2 2025",schema,["Revenue","Spend"],[]) is None
    assert parse_intent("Predict Revenue from Spend using ridge",schema,["Revenue","Spend"],[]) is None


def test_group_superlative_is_computed_and_mixed_bindings_use_general_planner():
    from agents.agent3_analytics_ml.tools.plan_execution import analyze
    schema=[{"name":n} for n in ["Revenue","Profit","Region"]]
    intent=parse_intent("Calculate total Revenue by Region and identify the highest total",schema,["Revenue","Profit"],[])
    result=analyze(pd.DataFrame({"Revenue":[10.,40.],"Region":["East","West"]}),
                   {"action":intent.operation,"inputs":intent.columns,"parameters":intent.parameters})
    assert result["records"][0]["Region"]=="West"
    assert parse_intent("Calculate total Revenue and average Profit by Region",schema,["Revenue","Profit"],[]) is None


@pytest.mark.parametrize("question,operation", [
    ("Calculate mean Salary", "descriptive_statistics"),
    ("Calculate total Sales by District", "group_aggregation"),
    ("Find the relationship between Salary and Age", "correlation_analysis"),
    ("Classify Churn using Salary and Age", "train_classifier"),
    ("Predict Sales from Salary and Age", "train_regressor"),
    ("Show the District distribution", "distribution_analysis"),
])
def test_parser_generalizes_to_other_schemas(question,operation):
    fields=[{"name":n} for n in ["Salary","Age","Sales","District","Churn"]]
    intent=parse_intent(question,fields,["Salary","Age","Sales"],[])
    assert intent and intent.operation==operation


def test_fast_plan_uses_no_llm_for_an_exact_request():
    context={"business_question":"Calculate total Amount by Branch", "columns":[{"name":"Amount"},{"name":"Branch"}],
             "numerical_columns":["Amount"],"categorical_columns":["Branch"],"temporal_columns":[]}
    with patch("core.llm_config.get_groq_llm",side_effect=AssertionError("No remote call required")):
        plan=generate_analysis_plan(context)
    assert plan.generation_mode=="schema" and plan.analysis_steps[0].parameters["aggregations"]=={"Amount":"sum"}


def test_explicit_failure_and_clarification_routes():
    assert route_after_agent1({"errors":["unreadable"]})=="error_handler"
    assert route_after_agent2({"analysis_plan":{"status":"needs_clarification"}})=="clarification_handler"
    assert route_after_agent3({"analysis_results":{"status":"error"}})=="error_handler"


def test_last_stage_exception_cannot_mark_the_workflow_completed():
    from core.routing import guarded
    def fail(state):
        raise RuntimeError("Memory storage unavailable")
    result=guarded(fail,"agent5")({"analysis_results":{"status":"completed"},"report_results":{"status":"completed"}})
    assert result["workflow_status"]=="error" and result["failed_agent"]=="agent5"


def test_partial_report_keeps_final_workflow_status_partial():
    from core.routing import guarded
    result=guarded(lambda state:{"memory_results":{"status":"ready"}},"agent5")(
        {"analysis_results":{"status":"completed"},"report_results":{"status":"partial"}})
    assert result["workflow_status"]=="partial"


def test_parent_graph_handles_file_errors_without_running_later_agents(tmp_path):
    from graph import build_datapilot_graph
    result=build_datapilot_graph().invoke({"file_path":str(tmp_path/"missing.csv"),"business_question":"Mean Revenue"})
    assert result["workflow_status"]=="error" and result["memory_results"]["status"]=="skipped"
    assert set(result["agent_timings"])=={"agent1"}


def test_ambiguous_question_requests_clarification_without_computation(tmp_path):
    from main import run_datapilot
    p=tmp_path/"data.csv"; pd.DataFrame({"Revenue":[10,20],"Region":["A","B"]}).to_csv(p,index=False)
    with patch("core.llm_config.get_groq_llm",side_effect=AssertionError("Clarification is local")):
        result=run_datapilot(str(p),"Why are sales bad?")
    assert result["workflow_status"]=="needs_clarification" and result["clarification_questions"]
    assert "agent3" not in result["agent_timings"]


def test_numeric_question_never_answers_with_the_business_objective():
    state={"run_id":"no-numeric-answer", "analysis_results":{"status":"completed","eda":{"summary_stats":{"Profit":{"mean":10}}}},
           "question_analysis":{"business_objective":"Mean profit for Online"}}
    out=run_agent5(state)
    response=ask_agent5("What is mean Profit for Online?",state["run_id"],out["memory_access_token"])
    assert response["status"]=="not_in_context"


@pytest.mark.parametrize("question", ["Which model was selected?", "What is the chosen model?", "Which is the best-performing model?"])
def test_selected_model_wording_uses_the_saved_best_model(question):
    state={"run_id":"model-phrasing","analysis_results":{"status":"completed","model_comparison":{"best_model":"ridge"}}}
    indexed=run_agent5(state)
    answer=ask_agent5(question,state["run_id"],indexed["memory_access_token"])
    assert answer["status"]=="answered" and "ridge" in answer["answer"] and answer["citations"]


def test_explicit_cross_run_comparison_requires_both_capabilities():
    def index(name, model):
        state={"run_id":name,"analysis_results":{"status":"completed","model_comparison":{"best_model":model}}}
        return {**state,**run_agent5(state)}
    a,b=index("comparison-one","ridge"),index("comparison-two","random_forest")
    q="Compare the best model across both runs"
    denied=ask_agent5(q,a["run_id"],a["memory_access_token"],additional_runs={b["run_id"]:"wrong-token-01234567890123456"})
    assert denied["status"]=="blocked"
    response=ask_agent5(q,a["run_id"],a["memory_access_token"],additional_runs={b["run_id"]:b["memory_access_token"]})
    assert response["status"]=="answered"
    assert {c["run_id"] for c in response["citations"]}=={a["run_id"],b["run_id"]}


def test_bad_optional_llm_citations_fall_back_to_sources(monkeypatch):
    import json
    state={"run_id":"llm-citation-guard", "analysis_results":{"status":"completed","model_comparison":{"best_model":"ridge"}}}
    out=run_agent5(state)
    monkeypatch.setenv("AGENT5_USE_LLM","true")
    client=Mock(); client.bind.return_value=client
    client.invoke.return_value=Mock(content=json.dumps({"chunk_ids":["fabricated"]}), usage_metadata={})
    with patch("core.llm_config.get_groq_llm",return_value=client):
        response=ask_agent5("Which model is best?",state["run_id"],out["memory_access_token"])
    assert response["status"]=="answered" and "fabricated" not in response["answer"]
    assert any("failed" in w for w in response["run_metadata"]["warnings"])


def test_artifact_ingestion_blocks_paths_outside_outputs(tmp_path,monkeypatch):
    from core.agent3_config import settings
    from agents.agent5_memory_qa.ingest.artifacts import read_artifact
    from models.agent5_models import SecurityError
    monkeypatch.setattr(settings,"OUTPUT_DIR",tmp_path/"outputs")
    path=tmp_path/"private.md";path.write_text("Private material")
    with pytest.raises(SecurityError):read_artifact(path)


def test_markdown_report_only_ingestion_is_attributed_and_not_numeric_evidence(tmp_path,monkeypatch):
    from core.agent3_config import settings
    from agents.agent5_memory_qa.ingest.artifacts import ingest_artifacts
    monkeypatch.setattr(settings,"OUTPUT_DIR",tmp_path)
    path=tmp_path/"report.md";path.write_text("# Recommendations\n\nReview the observed retention findings before deployment.")
    result=ingest_artifacts(report_path=path,run_id="report-only")
    assert result["memory_results"]["status"]=="ready"
    response=ask_agent5("What does the report recommend?","report-only",result["memory_access_token"])
    assert response["status"]=="answered" and response["citations"][0]["source_type"]=="report"


def test_string_target_models_keep_full_precision(tmp_path,monkeypatch):
    import numpy as np
    from main import run_datapilot
    from core.agent3_config import settings
    monkeypatch.setattr(settings,"OUTPUT_DIR",tmp_path/"outputs")
    monkeypatch.setenv("AGENT4_USE_LLM","false")
    rng=np.random.default_rng(493)
    frame=pd.DataFrame({"Tenure":rng.uniform(1,60,100),"Spend":rng.uniform(10,100,100)})
    frame["Churn"]=np.where(frame.Tenure+rng.normal(0,4,100)<30,"Yes","No")
    p=tmp_path/"labels.csv";frame.to_csv(p,index=False)
    result=run_datapilot(str(p),"Classify Churn using Tenure and Spend")
    assert result["workflow_status"]=="completed",result.get("errors")
    assert len(result["analysis_results"]["models"])==2
    assert all(m["test_metrics"]["accuracy"]>=.5 for m in result["analysis_results"]["models"])


def test_unconfigured_gemini_falls_back_without_mixing_embedding_spaces(monkeypatch):
    monkeypatch.setenv("AGENT5_EMBEDDINGS","gemini")
    monkeypatch.delenv("GEMINI_API_KEY",raising=False)
    from agents.agent5_memory_qa.stores.chroma_store import backend_status
    state={"run_id":"embedding-fallback","analysis_results":{"status":"completed","model_comparison":{"best_model":"ridge"}}}
    result=run_agent5(state)
    assert result["memory_results"]["status"]=="ready"
    answer=ask_agent5("Which model is best?",state["run_id"],result["memory_access_token"])
    assert answer["status"]=="answered" and "ridge" in answer["answer"]
    assert answer["run_metadata"]["embedder_id"]=="tfidf-bm25-rrf-mmr"
    assert any("Gemini" in warning for warning in answer["run_metadata"]["warnings"])


def test_source_matching_also_requires_the_requested_numeric_answer():
    from agents.agent5_memory_qa.query.verify import verify_answer
    from agents.agent5_memory_qa.ingest.evidence import prepare_evidence
    from models.agent5_models import QAAnswer,Citation
    state={"analysis_results":{"status":"completed","eda":{"x":{"mean":10}}},
           "question_analysis":{"business_objective":"Mean Profit for Online"}}
    chunks,_,_=prepare_evidence(state,"numeric-completeness")
    context=next(c for c in chunks if c.metadata.source_type=="business_context")
    answer=QAAnswer(status="answered",answer=f"{context.text} [{context.chunk_id}]",
        citations=[Citation(chunk_id=context.chunk_id,source_type="business_context",run_id="numeric-completeness",snippet=context.text)])
    assert verify_answer(answer,[(context,1)],"What is mean Profit for Online?").status=="not_in_context"


def test_no_model_sentinel_is_not_presented_as_a_selected_algorithm():
    state={"run_id":"no-trained-model","analysis_results":{"status":"completed","model_comparison":{"best_model":"none"}}}
    result=run_agent5(state)
    answer=ask_agent5("Which model is best?",state["run_id"],result["memory_access_token"])
    assert answer["status"]=="needs_new_analysis" and not answer["numbers_verified"]
