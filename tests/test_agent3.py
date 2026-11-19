"""Regression coverage for the DataPilot -> Agent 3 -> frontend integration."""
import json
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

from agents.agent2_analysis_planning.models import AnalysisPlan
from agents.agent3_analytics_ml.agent import run_agent3
from core.agent3_config import settings


@pytest.fixture(autouse=True)
def isolated_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "OUTPUT_DIR", tmp_path / "outputs")
    monkeypatch.setenv("AGENT3_USE_LLM", "false")
    monkeypatch.setenv("AGENT4_USE_LLM", "false")


@pytest.fixture
def dataset():
    rng = np.random.default_rng(42)
    x = rng.normal(size=120)
    return pd.DataFrame({"date": pd.date_range("2024-01-01", periods=120),
                         "region": ["East", "West"] * 60, "spend": x,
                         "revenue": 20 + 2*x + rng.normal(size=120)})


def make_plan(action="group_aggregation", inputs=None, parameters=None):
    return {"business_objective": "Understand revenue by region", "problem_type": "descriptive",
            "feature_columns": ["region", "spend", "revenue"],
            "analytical_approach": {"primary_method": "Aggregation", "justification": "Compare observed regional revenue."},
            "analysis_steps": [{"step_id": "A1", "name": "Regional revenue", "action": action,
                                "inputs": inputs or ["region", "revenue"], "parameters": parameters or {"group_by": "region", "agg": "sum"},
                                "reason": "Answer the question", "expected_output": "Computed results", "depends_on": []}],
            "status": "ready"}


def run(dataset, plan):
    return run_agent3({"dataset": dataset, "business_question": "Compare revenue by region",
                       "analysis_plan": plan, "question_analysis": {"time_column": "date"}})


def test_descriptive_results_and_strict_json(dataset):
    original = dataset.copy(deep=True)
    result = run(dataset, make_plan())
    assert not result.get("errors"), result
    output = result["analysis_results"]
    assert output["status"] == "completed"
    records = output["step_results"][0]["data"]["records"]
    actual = {r["region"]: r["revenue"] for r in records}
    expected = dataset.groupby("region")["revenue"].sum().to_dict()
    assert actual == pytest.approx(expected)
    assert output["models"] == []
    json.dumps(output, allow_nan=False)
    pd.testing.assert_frame_equal(dataset, original)
    assert (settings.OUTPUT_DIR / result["run_id"] / "results.json").is_file()


@pytest.mark.parametrize("parameters", [{}, {"mapping": {"Order_ID": "string", "revenue": "numeric"}}])
def test_mixed_dataset_dtype_correction_does_not_cast_order_ids(dataset, parameters):
    df = dataset.copy()
    df.insert(0, "Order_ID", [f"ORD{i:04d}" for i in range(len(df))])
    plan = make_plan("descriptive_statistics", ["spend", "revenue"], {})
    plan["preprocessing_steps"] = [
        {"step_id": "P1", "operation": "correct_dtypes", "columns": ["*"],
         "parameters": parameters, "reason": "Ensure correct analytical dtypes"},
        {"step_id": "P2", "operation": "handle_missing_values", "columns": ["spend", "revenue"],
         "parameters": {"strategy": "median_for_numeric"}, "depends_on": ["P1"], "reason": "Complete numeric values"},
    ]
    plan["analysis_steps"][0]["depends_on"] = ["P2"]
    plan["analysis_steps"].append({"step_id": "A2", "action": "correlation_analysis", "name": "Numeric association",
                                   "inputs": ["spend", "revenue"], "parameters": {"method": "pearson"},
                                   "depends_on": ["P2"], "reason": "Answer the question", "expected_output": "Correlation"})
    result = run(df, plan)
    assert not result.get("errors"), result
    assert result["analysis_results"]["status"] == "completed"
    assert all(s["status"] == "completed" for s in result["analysis_results"]["step_results"])
    assert result["analysis_results"]["analysis_plan"]["preprocessing_steps"][0]["parameters"] == parameters
    assert df.Order_ID.iloc[57] == "ORD0057"


@pytest.mark.parametrize("action,params", [("correlation_analysis", {"method": "spearman"}),
                                           ("t_test", {"test": "welch"})])
def test_statistics(dataset, action, params):
    inputs = ["spend", "revenue"] if action == "correlation_analysis" else ["revenue", "region"]
    result = run(dataset, make_plan(action, inputs, params))
    assert not result.get("errors"), result
    data = result["analysis_results"]["step_results"][0]["data"]
    if action == "correlation_analysis":
        assert data["pairs"][0]["coefficient"] > 0.7
    else:
        assert 0 <= data["p_value"] <= 1


def test_time_features_filter_and_dependencies(dataset):
    plan = make_plan()
    plan["preprocessing_steps"] = [
        {"step_id": "P1", "operation": "create_time_features", "columns": ["date"],
         "parameters": {"features": {"month": "month"}}, "reason": "Compare months", "validation": "Month exists"},
        {"step_id": "P2", "operation": "filter_rows", "columns": ["month"], "depends_on": ["P1"],
         "parameters": {"column": "month", "operator": "eq", "value": 1}, "reason": "January", "validation": "Only January"},
    ]
    plan["analysis_steps"][0]["depends_on"] = ["P2"]
    result = run(dataset, plan)
    assert not result.get("errors"), result
    rows = result["analysis_results"]["step_results"][-1]["data"]["records"]
    assert sum(r["revenue"] for r in rows) == pytest.approx(dataset.loc[dataset.date.dt.month == 1, "revenue"].sum())


@pytest.mark.parametrize("has_missing_values", [False, True])
def test_numeric_imputation_unblocks_the_dependent_analysis_plan(dataset, has_missing_values):
    df = dataset.copy(deep=True)
    if has_missing_values:
        df.loc[0, "revenue"] = np.nan
        df.loc[1, "spend"] = np.nan
    plan = make_plan("descriptive_statistics", ["spend", "revenue"], {})
    plan["preprocessing_steps"] = [
        {"step_id": "P1", "operation": "correct_dtypes", "columns": ["spend", "revenue"],
         "parameters": {"dtypes": {"spend": "float64", "revenue": "float64"}}, "reason": "Numeric inputs"},
        {"step_id": "P2", "operation": "handle_missing_values", "columns": ["spend", "revenue"],
         "parameters": {"strategy": "median_for_numeric"}, "depends_on": ["P1"], "reason": "Fill numeric gaps"},
    ]
    plan["analysis_steps"][0]["depends_on"] = ["P2"]
    for step_id, action, columns, parameters in [
        ("A2", "correlation_analysis", ["spend", "revenue"], {"method": "pearson"}),
        ("A3", "group_aggregation", ["region", "revenue"], {"group_by": "region", "agg": "mean"}),
        ("A4", "anova_test", ["revenue", "region"], {"group_by": "region"}),
    ]:
        plan["analysis_steps"].append({"step_id": step_id, "name": action, "action": action,
                                       "inputs": columns, "parameters": parameters, "depends_on": ["P2"],
                                       "reason": "Analyze completed numeric data", "expected_output": "Computed result"})
    result = run(df, plan)
    assert not result.get("errors"), result
    assert result["analysis_results"]["status"] == "completed"
    assert [s["status"] for s in result["analysis_results"]["step_results"]] == ["completed"] * 6
    rows = result["analysis_results"]["step_results"][4]["data"]["records"]
    expected = df.assign(revenue=df.revenue.fillna(df.revenue.median())).groupby("region").revenue.mean()
    assert {r["region"]: r["revenue"] for r in rows} == pytest.approx(expected.to_dict())


def test_discount_profit_plan_groups_tests_and_includes_profit_in_summary():
    df = pd.DataFrame({"Discount_Percent": [0, 0, 0, 5, 5, 5, 10, 10, 10],
                       "Profit_INR": [100.0, 110.0, 90.0, 70.0, 80.0, 60.0, 30.0, 40.0, 20.0]})
    plan = make_plan("group_aggregation", list(df.columns), {
        "group_by": "Discount_Percent", "aggregations": {"Discount_Percent": "mean", "Profit_INR": "mean"}})
    plan["feature_columns"] = ["Discount_Percent"]
    plan["analysis_steps"][0]["step_id"] = "A3"
    for sid, action, parameters in [("A4", "anova_test", {}),
                                     ("A5", "hypothesis_test", {"test": "kruskal_wallis"})]:
        plan["analysis_steps"].append({"step_id": sid, "name": action, "action": action,
                                       "inputs": list(df.columns), "parameters": parameters,
                                       "reason": "Compare profit across discount levels", "expected_output": "Grouped test"})
    result = run(df, plan)
    assert not result.get("errors"), result
    output = result["analysis_results"]
    assert output["status"] == "completed"
    assert "Profit_INR" in output["eda"]["summary_stats"]
    assert output["analysis_plan"] == AnalysisPlan.model_validate(plan).model_dump()
    for test in output["statistical_results"]:
        checked = test["assumptions_checked"]
        assert checked["group_sizes"] == [3, 3, 3]
        assert checked["value_column"] == "Profit_INR"
        assert checked["group_source_step"] == "A3"


def test_unsupported_step_blocks_dependent_steps(dataset):
    plan = make_plan("cohort_analysis")
    second = {**plan["analysis_steps"][0], "step_id": "A2", "action": "descriptive_statistics", "depends_on": ["A1"]}
    plan["analysis_steps"].append(second)
    result = run(dataset, plan)
    assert result["errors"]
    assert result["analysis_results"]["status"] == "partial"
    assert [r["status"] for r in result["analysis_results"]["step_results"]] == ["error", "blocked"]


def test_clarification_and_upstream_failure_skip_execution(dataset):
    plan = make_plan()
    plan.update(status="needs_clarification", clarification_questions=["Which revenue period?"])
    assert run(dataset, plan)["analysis_results"]["status"] == "skipped"
    assert run_agent3({"errors": ["Agent 2 failed"]})["analysis_results"]["status"] == "skipped"


@pytest.mark.parametrize("extension", ["csv", "xlsx"])
def test_file_loading_matches_existing_upload_formats(dataset, tmp_path, extension):
    path = tmp_path / f"dataset.{extension}"
    if extension == "csv":
        dataset.to_csv(path, index=False)
    else:
        dataset.to_excel(path, index=False)
    result = run_agent3({"file_path": str(path), "business_question": "Compare regions", "analysis_plan": make_plan()})
    assert not result.get("errors"), result


@pytest.mark.parametrize("problem,action,algorithm,metric", [
    ("predictive_regression", "train_regressor", "Linear Regression", "rmse"),
    ("predictive_classification", "train_classifier", "Logistic Regression", "accuracy"),
])
def test_model_training_and_artifacts(dataset, problem, action, algorithm, metric):
    plan = make_plan(action, ["spend", "region"], {"algorithm": algorithm})
    plan.update(problem_type=problem, target_variable="revenue", feature_columns=["spend", "region"],
                candidate_algorithms=[{"name": algorithm, "purpose": "Prediction", "reason": "Baseline"}],
                evaluation_strategy={"metrics": [metric]})
    if problem == "predictive_classification":
        dataset = dataset.copy()
        dataset["revenue"] = (dataset.revenue > dataset.revenue.median()).astype(int)
    result = run(dataset, plan)
    assert not result.get("errors"), result
    output = result["analysis_results"]
    assert output["models"] and output["models"][0]["test_metrics"][metric] >= 0
    assert Path(output["models"][0]["artifact_path"]).is_file()
    assert Path(output["predictions"]["path"]).is_file()


def test_forecasting_sorts_dates_and_computes_zero_error():
    df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=70), "units": [20.0] * 70}).sample(frac=1, random_state=42)
    plan = make_plan("train_forecasting_model", ["date", "units"], {"time_column": "date"})
    plan.update(problem_type="time_series_forecasting", target_variable="units", feature_columns=["date"],
                candidate_algorithms=[{"name": "seasonal_naive", "purpose": "Forecast", "reason": "Baseline"}],
                evaluation_strategy={"metrics": ["mape"]})
    result = run(df, plan)
    assert not result.get("errors"), result
    assert result["analysis_results"]["models"][0]["test_metrics"]["mape"] == 0.0


def test_full_datapilot_graph(dataset, tmp_path):
    from graph import build_datapilot_graph
    path = tmp_path / "regional_revenue.csv"
    dataset.to_csv(path, index=False)
    understanding = {"business_objective": "Compare revenue", "target_variable": None,
                     "problem_type": "descriptive", "relevant_features": ["region", "revenue"],
                     "analysis_focus": [], "assumptions": [], "ambiguities": []}
    with patch("agents.agent1_business_data.agent.analyze_business_question", return_value=Mock(model_dump=lambda: understanding)), \
         patch("agents.agent2_analysis_planning.agent2.generate_analysis_plan", return_value=AnalysisPlan.model_validate(make_plan())):
        result = build_datapilot_graph().invoke({"file_path": str(path), "business_question": "Compare revenue by region"})
    assert result["dataset_profile"]["summary"]["rows"] == len(dataset)
    assert result["analysis_plan"]["status"] == "ready"
    assert result["analysis_results"]["status"] == "completed"


def test_frontend_displays_results_and_retains_downloads(dataset):
    from streamlit.testing.v1 import AppTest
    result = run(dataset, make_plan())["analysis_results"]
    app = AppTest.from_string("from frontend.agent3_results import render_agent3_results\nimport streamlit as st\nrender_agent3_results(st.session_state.result)")
    app.session_state["result"] = result
    app.run(timeout=30)
    assert not app.exception
    assert any("Agent 3" in item.value for item in app.header)
    assert len(app.dataframe) >= 2
    app.run(timeout=30)
    assert not app.exception
    assert app.session_state["result"]["status"] == "completed"


def test_frontend_upload_to_three_agent_results(dataset, tmp_path):
    """Run the actual app with real graph nodes and offline upstream model replies."""
    from streamlit.testing.v1 import AppTest
    understanding = {"business_objective": "Compare revenue", "target_variable": None,
                     "problem_type": "descriptive", "relevant_features": ["region", "revenue"],
                     "analysis_focus": [], "assumptions": [], "ambiguities": []}
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "frontend" / "app.py"), default_timeout=60).run()
    app.file_uploader[0].upload("regional_revenue.csv", dataset.to_csv(index=False).encode()).run()
    app.text_area[0].set_value("Compare revenue by region").run()
    with patch("agents.agent1_business_data.agent.analyze_business_question", return_value=Mock(model_dump=lambda: understanding)), \
         patch("agents.agent2_analysis_planning.agent2.generate_analysis_plan", return_value=AnalysisPlan.model_validate(make_plan())):
        app.button(key="analyze_dataset").click().run(timeout=60)
    assert not app.exception
    assert not app.error
    assert any("Agent 3" in item.value for item in app.header)
    assert app.session_state["datapilot_final_state"]["analysis_results"]["status"] == "completed"
    app.run(timeout=60)
    assert not app.exception
    assert any("Agent 3" in item.value for item in app.header)


def test_chart_consumes_aggregate_output(dataset):
    plan = make_plan()
    plan["analysis_steps"].append({"step_id": "A2", "name": "Regional chart", "action": "generate_visualization",
                                   "inputs": ["A1"], "parameters": {"chart_type": "bar", "x": "region", "y": "revenue"},
                                   "reason": "Compare regions", "expected_output": "A chart", "depends_on": ["A1"]})
    result = run(dataset, plan)
    assert not result.get("errors"), result
    chart = next(v for v in result["analysis_results"]["visualizations"] if v["id"] == "A2")
    assert Path(chart["path"]).is_file()


def test_clustering_persists_labels_and_model():
    rng = np.random.default_rng(42)
    df = pd.DataFrame(np.vstack([rng.normal(-3, 0.2, (20, 2)), rng.normal(3, 0.2, (20, 2))]), columns=["x", "y"])
    plan = make_plan("train_clustering", ["x", "y"], {"algorithm": "kmeans"})
    plan.update(problem_type="clustering", feature_columns=["x", "y"],
                candidate_algorithms=[{"name": "K-Means", "purpose": "Segment", "reason": "Baseline"}],
                evaluation_strategy={"metrics": ["silhouette"]})
    result = run(df, plan)
    assert not result.get("errors"), result
    assert Path(result["analysis_results"]["models"][0]["artifact_path"]).is_file()
    labels = pd.read_csv(result["analysis_results"]["predictions"]["path"])
    assert len(labels) == len(df)
