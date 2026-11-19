"""
Test offline deterministic fallback and reproducibility.
"""
import json
from pathlib import Path
from agents.agent3_analytics_ml.graph import build_analytics_ml_graph


def test_reproducibility():
    """Assert same seed produces identical evaluation metrics."""
    state_file = Path("tests/fixtures/agent3/states/churn.json")
    state1 = json.loads(state_file.read_text(encoding="utf-8"))
    state2 = json.loads(state_file.read_text(encoding="utf-8"))
    
    graph = build_analytics_ml_graph()
    res1 = graph.invoke(state1)["analytics_results"]
    res2 = graph.invoke(state2)["analytics_results"]
    
    # Compare test metrics across models
    metrics1 = [m["test_metrics"] for m in res1["models"]]
    metrics2 = [m["test_metrics"] for m in res2["models"]]
    assert metrics1 == metrics2

