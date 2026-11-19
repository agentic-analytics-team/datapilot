import streamlit as st
import pandas as pd
from pathlib import Path
import uuid
import hashlib
import sys

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from main import run_datapilot
from frontend.agent3_results import render_agent3_results
from frontend.agent4_results import render_agent4_results
from frontend.agent5_results import render_agent5_results


def render_analysis_plan(plan):
    """Render Agent 2's validated analysis plan in the Streamlit UI."""
    if not plan:
        st.warning("Agent 2 did not return an analysis plan.")
        return

    # Support both serialized dictionaries and Pydantic model objects.
    if hasattr(plan, "model_dump"):
        plan = plan.model_dump()

    st.subheader("🗺️ Analysis Plan")

    col1, col2, col3 = st.columns(3)
    col1.metric("Problem Type", str(plan.get("problem_type", "N/A")).replace("_", " ").title())
    col2.metric("Plan Status", str(plan.get("status", "N/A")).replace("_", " ").title())
    col3.metric("Analysis Steps", len(plan.get("analysis_steps") or []))

    st.write("**Business Objective**")
    st.write(plan.get("business_objective") or "Not specified.")

    st.write("**Target Variable**")
    st.write(plan.get("target_variable") or "Not specified.")

    st.write("**Feature Columns**")
    feature_columns = plan.get("feature_columns") or []
    if feature_columns:
        st.write(", ".join(map(str, feature_columns)))
    else:
        st.write("No feature columns specified.")

    # Analytical approach
    approach = plan.get("analytical_approach") or {}
    with st.expander("🎯 Analytical Approach", expanded=True):
        st.write("**Primary Method**")
        st.write(approach.get("primary_method", "Not specified."))
        st.write("**Justification**")
        st.write(approach.get("justification", "Not specified."))
        alternatives = approach.get("alternative_methods") or []
        if alternatives:
            st.write("**Alternative Methods**")
            for method in alternatives:
                st.write(f"- {method}")

    # Preprocessing
    preprocessing = plan.get("preprocessing_steps") or []
    with st.expander(f"🧹 Preprocessing Steps ({len(preprocessing)})", expanded=True):
        if preprocessing:
            for step in preprocessing:
                st.markdown(
                    f"**{step.get('step_id', 'Step')} — "
                    f"{step.get('operation', 'Operation')}**"
                )
                st.write("**Columns:**", ", ".join(map(str, step.get("columns") or [])) or "None")
                st.write("**Reason:**", step.get("reason", "Not specified."))
                st.write("**Validation:**", step.get("validation", "Not specified."))
                if step.get("parameters"):
                    st.json(step["parameters"])
                st.divider()
        else:
            st.info("No preprocessing steps are required.")

    # Analysis steps
    analysis_steps = plan.get("analysis_steps") or []
    with st.expander(f"📈 Analysis Steps ({len(analysis_steps)})", expanded=True):
        if analysis_steps:
            for step in analysis_steps:
                st.markdown(
                    f"**{step.get('step_id', 'Step')} — "
                    f"{step.get('name', 'Analysis task')}**"
                )
                st.write("**Action:**", step.get("action", "Not specified."))
                st.write("**Input Columns:**", ", ".join(map(str, step.get("inputs") or [])) or "None")
                st.write("**Reason:**", step.get("reason", "Not specified."))
                st.write("**Expected Output:**", step.get("expected_output", "Not specified."))
                dependencies = step.get("depends_on") or []
                st.write("**Dependencies:**", ", ".join(map(str, dependencies)) if dependencies else "None")
                if step.get("parameters"):
                    st.write("**Parameters:**")
                    st.json(step["parameters"])
                st.divider()
        else:
            st.info("No analysis steps were generated.")

    # Candidate algorithms
    algorithms = plan.get("candidate_algorithms") or []
    with st.expander(f"🤖 Candidate Algorithms ({len(algorithms)})"):
        if algorithms:
            st.dataframe(pd.json_normalize(algorithms), width="stretch")
        else:
            st.info("No machine-learning algorithms were selected for this plan.")

    # Evaluation strategy
    evaluation = plan.get("evaluation_strategy") or {}
    with st.expander("📏 Evaluation Strategy"):
        metrics = evaluation.get("metrics") or []
        st.write("**Metrics:**", ", ".join(map(str, metrics)) if metrics else "Not specified.")
        st.write("**Validation Method:**", evaluation.get("validation_method", "Not specified."))
        st.write("**Selection Criteria:**", evaluation.get("selection_criteria", "Not specified."))

    # Risks and assumptions
    risks = plan.get("risks_and_assumptions") or []
    with st.expander(f"⚠️ Risks and Assumptions ({len(risks)})"):
        if risks:
            st.dataframe(pd.json_normalize(risks), width="stretch")
        else:
            st.info("No risks or assumptions were recorded.")

    # Deliverables and clarification questions
    st.write("**Expected Deliverables**")
    deliverables = plan.get("expected_deliverables") or []
    if deliverables:
        for item in deliverables:
            st.write(f"- {item}")
    else:
        st.write("Not specified.")

    questions = plan.get("clarification_questions") or []
    if questions:
        st.warning("Agent 2 needs clarification:")
        for question in questions:
            st.write(f"- {question}")



def render_datapilot_results(final_state):
    if not final_state.get("dataset_profile") or not final_state.get("question_analysis"):
        st.header("3. DataPilot Results")
        for error in final_state.get("errors") or ["The dataset could not be analyzed."]:
            st.error(str(error))
        return
    if final_state.get("workflow_status") == "needs_clarification":
        st.warning("Please clarify the business question and analyze again.")
        for question in final_state.get("clarification_questions") or []:
            st.text(str(question))
    # --------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------

    st.divider()

    st.header("3. DataPilot Results")

    profile = final_state["dataset_profile"]
    summary = profile["summary"]
    quality = final_state["quality_report"]
    understanding = final_state["question_analysis"]

    # Dataset overview
    st.subheader("📊 Dataset Overview")

    col1, col2 = st.columns(2)

    col1.metric("Rows", summary["rows"])
    col2.metric("Columns", summary["columns"])

    # Column profiling
    st.subheader("🔍 Column Profiling")

    st.dataframe(
        pd.DataFrame(profile["columns"]),
        width="stretch"
    )

    # Data quality
    st.subheader("⚠️ Data Quality Report")

    if quality:
        st.dataframe(
            pd.DataFrame(quality),
            width="stretch"
        )
    else:
        st.success("No data quality issues detected.")

    # Business understanding
    st.subheader("🧠 Business Understanding")

    st.write(
        "**Business Objective:**",
        understanding["business_objective"]
    )

    st.write(
        "**Target Variable:**",
        understanding["target_variable"]
    )

    st.write(
        "**Problem Type:**",
        understanding["problem_type"]
    )

    st.write("**Relevant Features:**")

    for feature in understanding["relevant_features"]:
        st.write(f"- {feature}")

    st.write("**Analysis Focus:**")

    for focus in understanding["analysis_focus"]:
        st.write(f"- {focus}")

    st.write("**Assumptions:**")

    for assumption in understanding["assumptions"]:
        st.write(f"- {assumption}")

    st.write("**Ambiguities:**")

    for ambiguity in understanding["ambiguities"]:
        st.write(f"- {ambiguity}")

    # --------------------------------------------------
    # AGENT 2: ANALYSIS PLANNING
    # --------------------------------------------------

    st.divider()
    st.header("4. Agent 2 - Analysis Planning")

    analysis_plan = final_state.get("analysis_plan")

    if analysis_plan:
        render_analysis_plan(analysis_plan)
    else:
        st.warning("Agent 2 did not produce an analysis plan.")
        errors = final_state.get("errors") or []
        if errors:
            st.write("**Agent errors:**")
            for message in errors:
                st.error(str(message))

    st.divider()

    render_agent3_results(final_state.get("analysis_results"))

    st.divider()
    render_agent4_results(final_state.get("report_results"))

    st.divider()
    render_agent5_results(final_state)

    errors = final_state.get("errors") or []
    if errors:
        st.warning("DataPilot finished with errors. Review the messages above.")
        for message in errors:
            st.error(str(message))
    elif (final_state.get("analysis_results") or {}).get("status") == "skipped":
        st.info("Analytics is waiting for a ready analysis plan.")
    elif (final_state.get("report_results") or {}).get("status") == "skipped":
        st.info("Reporting is waiting for completed analytical evidence.")
    else:
        st.success("DataPilot workflow completed!")



# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="DataPilot",
    page_icon="📊",
    layout="wide"
)

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("📊 DataPilot")
st.subheader("Your AI-Powered Analytics Assistant")

st.write(
    "Upload your dataset, ask a business question, "
    "and let DataPilot perform the analysis."
)

st.divider()

# --------------------------------------------------
# DATASET UPLOAD
# --------------------------------------------------

st.header("1. Upload Your Dataset")

uploaded_file = st.file_uploader(
    "Choose a CSV or Excel file",
    type=["csv", "xlsx"]
)

if uploaded_file is not None:

    upload_dir = PROJECT_ROOT / "uploads"
    upload_dir.mkdir(exist_ok=True)
    file_extension = Path(uploaded_file.name).suffix.lower()
    upload_digest = hashlib.sha256(uploaded_file.getvalue()).hexdigest()
    if st.session_state.get("datapilot_upload_digest") != upload_digest:
        file_path = upload_dir / f"{uuid.uuid4().hex}{file_extension}"
        file_path.write_bytes(uploaded_file.getvalue())
        st.session_state["datapilot_upload_digest"] = upload_digest
        st.session_state["datapilot_upload_path"] = str(file_path)
        st.session_state.pop("datapilot_final_state", None)
    file_path = Path(st.session_state["datapilot_upload_path"])

    st.success(f"Uploaded: {uploaded_file.name}")

    try:
        # Read dataset for preview
        if file_extension == ".csv":
            df = pd.read_csv(file_path)
        else:
            df = pd.read_excel(file_path)

        if df.empty or len(df.columns) == 0:
            st.error("The uploaded dataset is empty.")
            st.stop()

        # Dataset information
        col1, col2, col3 = st.columns(3)

        col1.metric("Total Rows", len(df))
        col2.metric("Total Columns", len(df.columns))
        col3.metric("File Size", f"{len(uploaded_file.getvalue()) / 1024:.2f} KB")

        # Preview
        st.subheader("Dataset Preview")

        st.dataframe(
            df.head(10),
            width="stretch"
        )

    except Exception as error:
        st.error(f"Unable to read dataset: {error}")
        st.stop()

    st.divider()

    # --------------------------------------------------
    # BUSINESS QUESTION
    # --------------------------------------------------

    st.header("2. Ask Your Business Question")

    business_question = st.text_area(
        "What would you like to understand?",
        placeholder=(
            "Example: Why did sales decrease "
            "in the second quarter?"
        ),
        height=100
    )

    # --------------------------------------------------
    # EXECUTE DATAPILOT
    # --------------------------------------------------

    if st.button("🚀 Analyze Dataset", type="primary", key="analyze_dataset"):

        if not business_question.strip():
            st.warning("Please enter a business question.")

        else:

            try:
                with st.spinner(
                    "DataPilot is analyzing your data and preparing your report..."
                ):

                    final_state = run_datapilot(
                        file_path=str(file_path.resolve()),
                        business_question=business_question
                    )


                st.session_state["datapilot_final_state"] = final_state
                st.session_state["datapilot_result_key"] = (upload_digest, business_question.strip())

            except Exception as error:
                st.error(
                    f"DataPilot execution failed: "
                    f"{type(error).__name__}: {error}"
                )

    saved_state = st.session_state.get("datapilot_final_state")
    if saved_state and st.session_state.get("datapilot_result_key") == (upload_digest, business_question.strip()):
        render_datapilot_results(saved_state)

else:
    st.info("Upload a dataset to get started.")
