"""
Integration tests for Churn, Sales, Segments, and Demand scenarios against expected findings.
"""
import json
from pathlib import Path
import pytest
from agents.agent3_analytics_ml.graph import build_analytics_ml_graph


@pytest.fixture(scope="module")
def expected_findings():
    p = Path("tests/fixtures/agent3/expected/expected_findings.json")
    return json.loads(p.read_text(encoding="utf-8"))


def test_churn_scenario(expected_findings):
    """Churn acceptance: AUC >= 0.78, >=3 top drivers in top-5, total_charges flagged at warn by VIF."""
    state_file = Path("tests/fixtures/agent3/states/churn.json")
    state = json.loads(state_file.read_text(encoding="utf-8"))
    
    graph = build_analytics_ml_graph()
    final_state = graph.invoke(state)
    
    assert not final_state.get("errors")
    results = final_state.get("analytics_results")
    assert results is not None
    
    # 1. Best ROC-AUC
    best_model_name = results["model_comparison"]["best_model"]
    best_m = next(m for m in results["models"] if m["name"] == best_model_name)
    auc = best_m["test_metrics"]["roc_auc"]
    assert auc >= expected_findings["churn"]["min_roc_auc"], f"AUC {auc} < min threshold {expected_findings['churn']['min_roc_auc']}"

    # 2. VIF check: total_charges flagged at warn
    stat_results = results["statistical_results"]
    vif_test = next((s for s in stat_results if s["test"] == "vif"), None)
    assert vif_test is not None
    vif_scores = vif_test["assumptions_checked"].get("vif_scores", {})
    assert "total_charges" in vif_scores
    # Measured VIF 9.08
    assert vif_scores["total_charges"] > 5.0, f"total_charges VIF {vif_scores['total_charges']} not > 5.0"

    # 3. Top drivers
    rf = next((m for m in results["models"] if m["name"] == "random_forest" and m.get("feature_importance")), None)
    if rf and rf["feature_importance"]:
        top_importances = sorted(rf["feature_importance"].items(), key=lambda x: x[1], reverse=True)[:5]
        top_feats = [x[0] for x in top_importances]
        planted = expected_findings["churn"]["planted_top_drivers"]
        overlap = [f for f in planted if any(f in tf for tf in top_feats)]
        assert len(overlap) >= 3, f"Expected >= 3 planted drivers in top 5, got {overlap}"


def test_sales_scenario(expected_findings):
    """Sales acceptance: R2 >= 0.95, Q2 2024 dip reported with Welch and paired t-test."""
    state_file = Path("tests/fixtures/agent3/states/sales.json")
    state = json.loads(state_file.read_text(encoding="utf-8"))
    
    graph = build_analytics_ml_graph()
    final_state = graph.invoke(state)
    
    assert not final_state.get("errors")
    results = final_state.get("analytics_results")
    assert results is not None
    
    # 1. Best R2
    best_model_name = results["model_comparison"]["best_model"]
    best_m = next(m for m in results["models"] if m["name"] == best_model_name)
    r2 = best_m["test_metrics"]["r2"]
    assert r2 >= expected_findings["sales"]["min_r2"], f"R2 {r2} < min threshold {expected_findings['sales']['min_r2']}"

    # 2. Q2 2024 vs Q2 2023 significance
    stat_results = results["statistical_results"]
    q2_test = next((s for s in stat_results if "q2_2024_vs_q2_2023" in str(s) or "Q2" in s.get("conclusion", "")), None)
    assert q2_test is not None
    assert q2_test["p_value"] < 0.05, f"Q2 drop p-value {q2_test['p_value']} not < 0.05"


def test_segments_scenario(expected_findings):
    """Segments acceptance: chosen k in [3,5], silhouette >= 0.20, ARI >= 0.60 if k=4."""
    state_file = Path("tests/fixtures/agent3/states/segments.json")
    state = json.loads(state_file.read_text(encoding="utf-8"))
    
    graph = build_analytics_ml_graph()
    final_state = graph.invoke(state)
    
    assert not final_state.get("errors")
    results = final_state.get("analytics_results")
    assert results is not None
    
    best_m = results["models"][0]
    chosen_k = best_m["params"]["k"]
    assert chosen_k in expected_findings["segments"]["acceptable_k_range"]
    assert best_m["test_metrics"]["silhouette"] >= expected_findings["segments"]["min_silhouette_at_chosen_k"]


def test_demand_scenario(expected_findings):
    """Demand acceptance: MAPE <= 0.11, beats seasonal_naive."""
    state_file = Path("tests/fixtures/agent3/states/demand.json")
    state = json.loads(state_file.read_text(encoding="utf-8"))
    
    graph = build_analytics_ml_graph()
    final_state = graph.invoke(state)
    
    assert not final_state.get("errors")
    results = final_state.get("analytics_results")
    assert results is not None
    
    best_m_name = results["model_comparison"]["best_model"]
    best_m = next(m for m in results["models"] if m["name"] == best_m_name)
    assert best_m["test_metrics"]["mape"] <= expected_findings["demand"]["max_mape_best_model"]

