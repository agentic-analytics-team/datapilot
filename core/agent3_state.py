"""
LangGraph state definitions for Agent 3.
"""
from typing import Any, Dict, List, Optional, TypedDict
import pandas as pd
from models.agent3_models import Agent1Output, Agent2Output, AnalyticsResults


class Agent3State(TypedDict, total=False):
    # Upstream state keys
    run_id: str
    scenario: Optional[str]
    user_input: Dict[str, Any]
    agent1_output: Dict[str, Any]
    agent2_output: Dict[str, Any]
    structured_dataset_path: str
    input_df: pd.DataFrame
    source_plan: Dict[str, Any]
    step_results: List[Dict[str, Any]]
    forecast_config: Dict[str, Any]
    future_forecast: Dict[str, Any]
    
    # Typed parsed schemas
    parsed_a1: Agent1Output
    parsed_a2: Agent2Output
    
    # Internal working objects
    df: pd.DataFrame
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    time_column: Optional[str]
    target_column: Optional[str]
    features: List[str]
    
    # Task plan
    task_plan: List[Dict[str, Any]]
    
    # Intermediate node outputs
    eda_results: Dict[str, Any]
    statistical_results: List[Dict[str, Any]]
    model_records: List[Dict[str, Any]]
    comparison_results: Dict[str, Any]
    predictions_payload: Optional[Dict[str, Any]]
    visualization_records: List[Dict[str, Any]]
    narration_text: Optional[str]
    
    # Metadata & execution records
    start_time: str
    start_perf: float
    llm_calls: List[Dict[str, Any]]
    
    # Downstream state keys
    analytics_results: Optional[Dict[str, Any]]
    errors: List[str]
    warnings: List[str]

