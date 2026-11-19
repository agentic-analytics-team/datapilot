"""
Node 9: narrate_results.
Generates concise plain-English summary grounded ONLY in computed metrics.
Enforces number verification guard.
"""
from typing import Any, Dict
from core.agent3_state import Agent3State
from ..llm import call_llm_narration


def narrate_results_node(state: Agent3State) -> Dict[str, Any]:
    """Synthesize results narration with verification."""
    analytics_payload = {
        "model_comparison": state.get("comparison_results", {}),
        "statistical_results": state.get("statistical_results", []),
        "eda": state.get("eda_results", {}),
        "step_results": state.get("step_results", []),
        "errors": state.get("errors", []),
    }
    scenario = state.get("scenario")
    narration, meta = call_llm_narration(analytics_payload, scenario=scenario)
    
    llm_calls = list(state.get("llm_calls", []))
    llm_calls.append({"node": "narrate_results", **meta})
    
    return {
        "narration_text": narration,
        "llm_calls": llm_calls
    }

