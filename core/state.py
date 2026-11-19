from typing import TypedDict, Any


class DataPilotState(TypedDict, total=False):
    # USER INPUTS
    file_path: str
    business_question: str

    # AGENT 1: BUSINESS UNDERSTANDING
    dataset: Any
    dataset_profile: dict[str, Any]
    quality_report: list[dict[str, Any]]
    question_analysis: dict[str, Any]

    # AGENT 2: ANALYSIS PLANNING
    analysis_plan: dict[str, Any]

    # AGENT 3: DATA ANALYTICS
    analysis_results: dict[str, Any]
    run_id: str

    # Reserved model output (Agent 3 currently includes ML in analysis_results).
    ml_results: dict[str, Any]

    # AGENT 4: REPORTS AND INSIGHTS
    report_results: dict[str, Any]
    report: str

    # AGENT 5: MEMORY
    memory_results: dict[str, Any]
    memory_access_token: str
    conversation_memory: list[dict[str, Any]]

    # ERROR HANDLING
    errors: list[str]
    workflow_status: str
    failed_agent: str
    clarification_questions: list[str]
    agent_timings: dict[str, float]


PipelineState = DataPilotState
