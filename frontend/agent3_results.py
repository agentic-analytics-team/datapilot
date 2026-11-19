"""Streamlit presentation for Agent 3's serialized analytics results."""
from pathlib import Path
import json

import pandas as pd
import streamlit as st

from core.agent3_config import settings


def _artifact_path(value):
    if not value:
        return None
    path = Path(value).resolve()
    if path.is_relative_to(settings.OUTPUT_DIR.resolve()) and path.is_file():
        return path
    return None


def render_agent3_results(results):
    st.header("5. Agent 3 - Analytics and machine learning")
    if not results:
        st.info("Agent 3 did not return results.")
        return
    status = results.get("status", "completed")
    st.metric("Execution status", status.replace("_", " ").title())
    for message in results.get("errors", []):
        st.error(str(message))
    for message in results.get("warnings", []):
        st.warning(str(message))
    for question in results.get("clarification_questions", []):
        st.info(str(question))
    if results.get("narration"):
        st.write(results["narration"])

    steps = results.get("step_results", [])
    if steps:
        st.subheader("Plan execution")
        st.dataframe(pd.DataFrame([
            {"Step": s["step_id"], "Operation": s["action"], "Status": s["status"], "Details": s.get("error", "")}
            for s in steps
        ]), hide_index=True, alt="Status of each planned analytics step")
        for step in steps:
            data = step.get("data")
            if not data:
                continue
            with st.expander(f"{step['step_id']} - {step.get('name', step['action'])}"):
                if isinstance(data, dict) and "records" in data:
                    st.dataframe(pd.DataFrame(data["records"]), hide_index=True,
                                 alt=f"Computed results for {step['step_id']}")
                    if data.get("truncated"):
                        st.caption(f"Showing the first 1,000 of {data['total_rows']} result rows.")
                elif isinstance(data, dict) and "visualization" in data:
                    st.caption("The chart is displayed below the result tables.")
                else:
                    st.json(data)

    eda = results.get("eda", {})
    if eda.get("summary_stats"):
        st.subheader("Descriptive statistics")
        st.dataframe(pd.DataFrame(eda["summary_stats"]).T, alt="Numeric summary statistics")
    statistics = results.get("statistical_results", [])
    if statistics:
        st.subheader("Statistical tests")
        st.dataframe(pd.json_normalize(statistics), hide_index=True, alt="Computed statistical tests and conclusions",
                     column_config={"p_value": st.column_config.NumberColumn("P-value", format="%.3e"),
                                    "statistic": st.column_config.NumberColumn("Statistic", format="%.4f")})

    comparison = results.get("model_comparison", {})
    if comparison.get("ranked_table"):
        st.subheader("Model comparison")
        st.write(comparison.get("justification", ""))
        st.dataframe(pd.json_normalize(comparison["ranked_table"]), hide_index=True,
                     alt="Models ranked by the requested evaluation metric")

    future = results.get('future_forecast')
    if future:
        st.subheader('Forecast for the requested period')
        st.caption(f"{future['forecast_start']} to {future['forecast_end']} · History through {future['training_end']} · Model: {future['model']}")
        st.metric(f"Estimated {future['target_column']} total", f"{future['total_prediction']:,.2f}")
        st.info('These are future point estimates, not actual sales. Confidence intervals have not been calculated.')
        st.dataframe(pd.DataFrame(future['monthly_totals']), hide_index=True,
                     column_config={'prediction': st.column_config.NumberColumn('Estimated total', format='%.2f')},
                     alt='Estimated sales totals for each requested future month')
        with st.expander('Forecast by date'):
            st.dataframe(pd.DataFrame(future['records']), hide_index=True, alt='Point estimates for the requested future dates')
        future_path = _artifact_path(future.get('path'))
        if future_path:
            st.download_button('Download future forecast', future_path.read_bytes(), file_name='future_forecast.csv',
                               mime='text/csv', key='agent3_future_forecast_download', on_click='ignore')

    for chart in results.get("visualizations", []):
        path = _artifact_path(chart.get("path"))
        if path:
            st.image(str(path), caption=chart.get("title"), alt=chart.get("description", "Analysis chart"), width=700)

    predictions = results.get("predictions") or {}
    if predictions.get("preview"):
        st.subheader("Holdout predictions")
        st.dataframe(pd.DataFrame(predictions["preview"]), hide_index=True, alt="Preview of holdout predictions")
    path = _artifact_path(predictions.get("path"))
    if path:
        st.download_button("Download predictions", path.read_bytes(), file_name="predictions.csv",
                           mime="text/csv", key="agent3_predictions", on_click="ignore")
    if results.get("run_metadata"):
        st.download_button("Download Agent 3 results", json.dumps(results, indent=2, allow_nan=False),
                           file_name="agent3_results.json", mime="application/json",
                           key="agent3_results_download", on_click="ignore")
