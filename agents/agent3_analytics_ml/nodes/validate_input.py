"""
Node 1: validate_input.
Validates LangGraph state on entry.
Raises InputContractError and populates state['errors'] on schema violation.
"""
from pathlib import Path
from typing import Any, Dict
import pandas as pd
from models.agent3_models import Agent1Output, Agent2Output, InputContractError
from core.agent3_state import Agent3State


def validate_input_node(state: Agent3State) -> Dict[str, Any]:
    """Validate input contract from upstream agents."""
    errors = list(state.get("errors", []))
    warnings = list(state.get("warnings", []))
    
    # 1. Check required state keys
    if "agent1_output" not in state or not state["agent1_output"]:
        err = "Missing required state key: 'agent1_output'"
        errors.append(err)
        raise InputContractError(err)
        
    if "agent2_output" not in state or not state["agent2_output"]:
        err = "Missing required state key: 'agent2_output'"
        errors.append(err)
        raise InputContractError(err)
        
    # 2. Pydantic validation of agent 1 and agent 2 outputs
    try:
        parsed_a1 = Agent1Output.model_validate(state["agent1_output"])
    except Exception as e:
        err = f"Agent 1 output failed schema validation: {str(e)}"
        errors.append(err)
        raise InputContractError(err)

    try:
        parsed_a2 = Agent2Output.model_validate(state["agent2_output"])
    except Exception as e:
        err = f"Agent 2 output failed schema validation: {str(e)}"
        errors.append(err)
        raise InputContractError(err)

    # 3. Check dataset existence
    dataset_path = state.get("structured_dataset_path") or (state.get("user_input", {}).get("dataset_path"))
    supplied_df = state.get("input_df")
    if not isinstance(supplied_df, pd.DataFrame) and not dataset_path:
        err = "Missing dataset path in state."
        errors.append(err)
        raise InputContractError(err)
        
    p = Path(dataset_path or ".")
    if not isinstance(supplied_df, pd.DataFrame) and not p.is_file():
        err = f"Dataset file does not exist: {dataset_path}"
        errors.append(err)
        raise InputContractError(err)

    # Quick read to validate target presence and single-class checks
    if isinstance(supplied_df, pd.DataFrame):
        df_preview = supplied_df
    else:
        from agents.agent1_business_data.profiler import load_dataset
        df_preview = load_dataset(str(p))
    target_var = parsed_a1.target_variable
    
    if parsed_a1.problem_type in ["classification", "regression"]:
        if not target_var:
            err = f"Target variable required for problem type '{parsed_a1.problem_type}'."
            errors.append(err)
            raise InputContractError(err)
        if target_var not in df_preview.columns:
            err = f"Target column '{target_var}' missing from dataset."
            errors.append(err)
            raise InputContractError(err)
            
        if parsed_a1.problem_type == "classification":
            # Check for single-class target
            full_y = df_preview[target_var].dropna()
            if full_y.nunique() < 2:
                err = f"Classification target '{target_var}' has only {full_y.nunique()} class; minimum 2 required."
                errors.append(err)
                raise InputContractError(err)

    return {
        "parsed_a1": parsed_a1,
        "parsed_a2": parsed_a2,
        "errors": errors,
        "warnings": warnings
    }

