from typing import List, Optional

from pydantic import BaseModel, Field
from core.llm_config import get_groq_llm


# ============================================================
# 1. Structured Output Schema
# ============================================================

class QuestionAnalysis(BaseModel):
    """Structured interpretation of a business question."""

    business_objective: str = Field(
        description="The user's primary business objective."
    )

    target_variable: Optional[str] = Field(
        default=None,
        description="The main dataset column being analyzed, if applicable."
    )

    relevant_features: List[str] = Field(
        default_factory=list,
        description="Existing dataset columns relevant to the question."
    )

    problem_type: str = Field(
        description=(
            "Analysis type: descriptive_analysis, diagnostic_analysis, "
            "predictive_analysis, prescriptive_analysis, or exploratory_analysis."
        )
    )

    time_column: Optional[str] = Field(
        default=None,
        description="The relevant date/time column, if applicable."
    )

    analysis_focus: List[str] = Field(
        default_factory=list,
        description="Specific analyses needed to answer the question."
    )

    assumptions: List[str] = Field(
        default_factory=list,
        description="Assumptions made while interpreting the question."
    )

    ambiguities: List[str] = Field(
        default_factory=list,
        description="Unclear aspects requiring clarification."
    )
    requires_clarification: bool = False
    clarification_questions: List[str] = Field(default_factory=list)
    interpretation_mode: str = "llm"


# ============================================================
# 2. Business Question Analyzer
# ============================================================

def analyze_business_question(
    business_question: str,
    dataset_summary: dict,
    column_profiles: list,
) -> QuestionAnalysis:
    """
    Use Groq to interpret a business question and return
    structured business understanding.
    """

    # --------------------------------------------------------
    # Step 1: Validate input
    # --------------------------------------------------------

    if not business_question or not business_question.strip():
        raise ValueError("Business question cannot be empty.")

    import os
    if os.getenv("DATAPILOT_PLANNING_MODE", "auto").lower() != "llm":
        from core.query_intent import parse_intent
        intent = parse_intent(business_question, column_profiles, dataset_summary.get("numeric_columns", []),
                              dataset_summary.get("datetime_columns", []))
        if intent is not None:
            return QuestionAnalysis(business_objective=business_question.strip(), target_variable=intent.target,
                                    relevant_features=[c for c in intent.columns if c != intent.target],
                                    problem_type=intent.problem_type, time_column=intent.time_column,
                                    analysis_focus=[intent.operation], assumptions=["Schema-resolved interpretation of an explicit analytical request."],
                                    ambiguities=[],interpretation_mode="schema")
        import re
        from core.query_intent import match_columns
        refs = match_columns(business_question, column_profiles)
        vague = re.search(r"\b(bad|poor|worse|improve|better)\b", business_question, re.I) and not re.search(r"\b(compared|versus|between|q[1-4]|20\d{2})\b",business_question,re.I)
        if (not refs and re.search(r"\b(mean|average|median|correlation|predict|forecast|total|sum)\b", business_question, re.I)) or vague:
            clarification = "Which exact dataset column, metric and time period should be analyzed?"
            return QuestionAnalysis(business_objective=business_question.strip(), relevant_features=refs,
                                    problem_type="exploratory", analysis_focus=[], ambiguities=[clarification],
                                    requires_clarification=True, clarification_questions=[clarification],interpretation_mode="schema")

    # --------------------------------------------------------
    # Step 2: Get the shared Groq model configuration
    # --------------------------------------------------------

    llm = get_groq_llm(temperature=0)

    # --------------------------------------------------------
    # Step 4: Prepare dataset context
    # --------------------------------------------------------

    dataset_context = {
        "rows": dataset_summary["rows"],
        "columns": dataset_summary["columns"],
        "numeric_columns": dataset_summary["numeric_columns"],
        "categorical_columns": dataset_summary["categorical_columns"],
        "datetime_columns": dataset_summary["datetime_columns"],
        "column_profiles": column_profiles,
    }

    # --------------------------------------------------------
    # Step 6: Configure structured output
    # --------------------------------------------------------

    structured_llm = llm.with_structured_output(
        QuestionAnalysis
    )

    # --------------------------------------------------------
    # Step 7: System prompt
    # --------------------------------------------------------

    system_prompt = """
You are DataPilot's Business Understanding Agent.

Your task is to understand the user's business question
and determine what analysis should be performed.

You do not perform the actual data analysis.

Follow these rules:

1. Identify the business objective.
2. Identify the target variable, if applicable.
3. Identify relevant dataset columns.
4. Determine the analysis type.
5. Identify the time column, if applicable.
6. Specify the analysis focus.
7. Record assumptions and ambiguities.

Important constraints:

- Use only column names present in the dataset metadata.
- Preserve the exact spelling of column names.
- Never invent columns or dataset facts.
- Return null when a target variable or time column
  cannot be identified.
- Do not calculate statistics.
- Do not claim a trend exists without evidence.

Analysis types:

- descriptive_analysis: What happened?
- diagnostic_analysis: Why did it happen?
- predictive_analysis: What may happen?
- prescriptive_analysis: What should be done?
- exploratory_analysis: What patterns exist?
"""

    # --------------------------------------------------------
    # Step 8: User prompt
    # --------------------------------------------------------

    user_prompt = f"""
Business question:
{business_question}

Dataset metadata:
{dataset_context}

Interpret the question and return the required
structured business understanding.
"""

    # --------------------------------------------------------
    # Step 9: Invoke Groq
    # --------------------------------------------------------

    raw_result = structured_llm.invoke(
        [
            ("system", system_prompt),
            ("human", user_prompt),
        ]
    )

    result = QuestionAnalysis.model_validate(raw_result)
    result.interpretation_mode = "llm"

    # --------------------------------------------------------
    # Step 10: Validate returned column names
    # --------------------------------------------------------

    valid_columns = {
        profile["name"]
        for profile in column_profiles
    }

    invalid_features = [
        feature
        for feature in result.relevant_features
        if feature not in valid_columns
    ]

    if invalid_features:
        raise ValueError(
            f"Groq returned nonexistent feature names: "
            f"{invalid_features}"
        )

    if (
        result.target_variable is not None
        and result.target_variable not in valid_columns
    ):
        raise ValueError(
            f"Groq returned an invalid target variable: "
            f"{result.target_variable}"
        )

    if (
        result.time_column is not None
        and result.time_column not in valid_columns
    ):
        raise ValueError(
            f"Groq returned an invalid time column: "
            f"{result.time_column}"
        )

    return result
