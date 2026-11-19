"""
Node 4: run_eda.
Executes deterministic EDA tools on dataset.
"""
from typing import Any, Dict
from core.agent3_state import Agent3State
from ..tools.eda import generate_eda_profile


def run_eda_node(state: Agent3State) -> Dict[str, Any]:
    """Execute EDA computation."""
    df = state["df"]
    features = list(state["features"])
    target_col = state.get("target_column")
    problem_type = state["parsed_a1"].problem_type
    if problem_type == "descriptive" and state.get("source_plan"):
        for step in state["source_plan"].get("analysis_steps", []):
            inputs = step.get("inputs", [])
            for column in (list(df.columns) if inputs == ["*"] else inputs):
                if column in df.columns and column not in features:
                    features.append(column)
    
    eda_profile = generate_eda_profile(
        df=df,
        features=features,
        target_col=target_col,
        problem_type=problem_type
    )
    
    return {"eda_results": eda_profile, "features": features}

