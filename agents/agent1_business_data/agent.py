from pathlib import Path

from core.state import DataPilotState
from .profiler import load_dataset, profile_dataset
from .quality import analyze_data_quality
from .question_analyzer import analyze_business_question


def run_agent1(state: DataPilotState) -> dict:
    """
    Agent 1: Business Understanding Agent

    Reads user inputs from the shared state,
    processes the dataset, and returns updates
    to the shared state.
    """

    print("\n[Agent 1] Starting business and data understanding...")

    # 1. Read user inputs from shared state
    file_path = state.get("file_path")
    business_question = state.get("business_question")

    if not file_path or not file_path.strip():
        raise ValueError("Dataset file path cannot be empty.")

    if not business_question or not business_question.strip():
        raise ValueError("Business question cannot be empty.")

    if not Path(file_path).exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    # 2. Load dataset
    print("[Agent 1] Loading dataset...")

    df = load_dataset(file_path)

    if df.empty:
        raise ValueError("The uploaded dataset contains no rows.")

    print(
        f"[Agent 1] Loaded {len(df)} rows "
        f"and {len(df.columns)} columns."
    )

    # 3. Profile dataset
    print("[Agent 1] Profiling dataset...")

    dataset_summary, column_profiles = profile_dataset(df)

    dataset_profile = {
        "summary": dataset_summary.model_dump(),
        "columns": [
            column.model_dump()
            for column in column_profiles
        ],
    }

    print("[Agent 1] Dataset profiling completed.")

    # 4. Analyze data quality
    print("[Agent 1] Checking data quality...")

    quality_issues = analyze_data_quality(df)

    quality_report = [
        issue.model_dump()
        for issue in quality_issues
    ]

    print(
        f"[Agent 1] Detected {len(quality_report)} "
        "data quality issue(s)."
    )

    # 5. Understand business question using Groq
    print("[Agent 1] Understanding business question using Groq...")

    question_analysis = analyze_business_question(
        business_question=business_question,
        dataset_summary=dataset_summary.model_dump(),
        column_profiles=[
            column.model_dump()
            for column in column_profiles
        ],
    )

    print("[Agent 1] Business question analysis completed.")

    # 6. Return updates to shared state
    print("[Agent 1] Updating shared state...")

    return {
        "dataset": df,
        "dataset_profile": dataset_profile,
        "quality_report": quality_report,
        "question_analysis": question_analysis.model_dump(),
    }