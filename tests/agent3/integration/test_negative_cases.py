"""
Negative test cases driven by tests/fixtures/agent3/negative/manifest.json.
Asserts proper InputContractError, skip_and_warn, and warn_and_continue handling.
"""
import json
from pathlib import Path
import pytest
from agents.agent3_analytics_ml.graph import build_analytics_ml_graph
from models.agent3_models import InputContractError


def test_negative_cases():
    manifest_path = Path("tests/fixtures/agent3/negative/manifest.json")
    cases = json.loads(manifest_path.read_text(encoding="utf-8"))
    
    graph = build_analytics_ml_graph()
    
    for c in cases:
        case_name = c["case"]
        file_path = Path(c["file"])
        expected_behavior = c["expect"]
        
        state = json.loads(file_path.read_text(encoding="utf-8"))
        
        if expected_behavior == "InputContractError":
            with pytest.raises(InputContractError):
                graph.invoke(state)
        else:
            final_state = graph.invoke(state)
            assert len(final_state.get("errors", [])) == 0, f"Case {case_name} should not produce unhandled errors"
            warnings = final_state.get("warnings", [])
            assert len(warnings) > 0, f"Case {case_name} expected warning, got none"

