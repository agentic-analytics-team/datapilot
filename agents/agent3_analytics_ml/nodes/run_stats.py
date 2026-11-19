"""
Node 5: run_statistical_tests.
Executes requested inferential statistical tests, checks assumptions, and flags VIF.
"""
from typing import Any, Dict, List
from core.agent3_state import Agent3State
from ..tools.stats import execute_technique


def run_stats_node(state: Agent3State) -> Dict[str, Any]:
    """Execute statistical techniques requested by Agent 2."""
    df = state["df"]
    a2 = state["parsed_a2"]
    scenario = state.get("scenario")
    warnings = list(state.get("warnings", []))
    
    stat_results: List[Dict[str, Any]] = list(state.get("statistical_results", []))
    
    for tech in a2.statistical_techniques:
        if state["parsed_a1"].problem_type == "clustering" and "cluster" in tech.variables and "cluster" not in df:
            continue  # Evaluated after labels are produced by train_models.
        tech_dict = tech.model_dump()
        res = execute_technique(df, tech_dict, scenario=scenario)
        stat_results.append(res)
        
        # If VIF warning found, elevate to global warnings
        if res.get("test") == "vif" and "Elevated" in res.get("conclusion", ""):
            warnings.append(res["conclusion"])

    return {
        "statistical_results": stat_results,
        "warnings": warnings
    }

