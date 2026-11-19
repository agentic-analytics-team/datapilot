"""
Node 8: generate_visualizations.
Renders publication-quality PNG charts using Matplotlib and Seaborn only.
"""
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
from core.agent3_state import Agent3State
from core.agent3_config import settings
from ..tools.viz import (
    save_correlation_heatmap,
    save_feature_importance_bar,
    save_confusion_matrix,
    save_residuals_plot,
    save_clustering_elbow_silhouette,
    save_forecast_plot
)


def generate_viz_node(state: Agent3State) -> Dict[str, Any]:
    """Generate diagnostic PNG charts."""
    run_id = state.get("run_id", "run_default")
    fig_dir = settings.OUTPUT_DIR / run_id / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    
    df = state["df"]
    features = state["features"]
    problem_type = state["parsed_a1"].problem_type
    target_col = state.get("target_column")
    models = state.get("model_records", [])
    
    viz_records: List[Dict[str, Any]] = [
        s["data"]["visualization"] for s in state.get("step_results", [])
        if s.get("status") == "completed" and "visualization" in s.get("data", {})
    ]
    future = state.get('future_forecast')
    if future:
        import pandas as pd
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 4.5))
        try:
            history = df.tail(60)
            ax.plot(pd.to_datetime(history[state['time_column']]), history[target_col], label='Observed history')
            ax.plot(pd.to_datetime([r['date'] for r in future['records']]),
                    [r['prediction'] for r in future['records']], label='Future estimate')
            ax.set_title('Requested future sales forecast')
            ax.set_ylabel(target_col)
            ax.legend()
            fig.autofmt_xdate()
            fig.tight_layout()
            future_path = fig_dir / 'future_forecast.png'
            fig.savefig(future_path, dpi=140)
        finally:
            plt.close(fig)
        viz_records.append({'id': 'viz_future_forecast', 'title': 'Future sales forecast (point estimates)',
                            'path': str(future_path), 'description': 'Observed history followed by model estimates for the requested future dates.',
                            'kind': 'future_forecast'})
    
    # 1. Correlation Heatmap
    corr_path = fig_dir / "correlation_heatmap.png"
    p = save_correlation_heatmap(df, features, corr_path)
    if p:
        viz_records.append({
            "id": "viz_correlation",
            "title": "Feature Correlation Heatmap",
            "path": str(corr_path),
            "description": "Pairwise correlation matrix across numeric attributes.",
            "kind": "correlation_matrix"
        })

    # 2. Problem-specific visualizations
    if problem_type == "classification":
        # Feature importance for top model
        for m in models:
            if m.get("feature_importance"):
                fi_path = fig_dir / "feature_importance.png"
                p = save_feature_importance_bar(m["feature_importance"], fi_path)
                if p:
                    viz_records.append({
                        "id": "viz_importance",
                        "title": f"Feature Importances ({m['name']})",
                        "path": str(fi_path),
                        "description": f"Top feature importances extracted from {m['name']}.",
                        "kind": "feature_importance"
                    })
                break
        # Confusion matrix
        best_m_name = state.get("comparison_results", {}).get("best_model")
        best_m = next((m for m in models if m["name"] == best_m_name), None)
        if best_m and "y_pred" in best_m and target_col:
            cm_path = fig_dir / "confusion_matrix.png"
            y_test = state["test_df"][target_col].values
            p = save_confusion_matrix(y_test, best_m["y_pred"], cm_path)
            if p:
                viz_records.append({
                    "id": "viz_confusion_matrix",
                    "title": "Holdout Confusion Matrix",
                    "path": str(cm_path),
                    "description": "Classification confusion matrix on test holdout.",
                    "kind": "confusion_matrix"
                })

    elif problem_type == "regression":
        # Residuals plot for best model
        best_m_name = state.get("comparison_results", {}).get("best_model")
        best_m = next((m for m in models if m["name"] == best_m_name), None)
        if best_m and "y_pred" in best_m and target_col:
            res_path = fig_dir / "residuals_plot.png"
            y_test = state["test_df"][target_col].values
            p = save_residuals_plot(y_test, best_m["y_pred"], res_path)
            if p:
                viz_records.append({
                    "id": "viz_residuals",
                    "title": "Model Residuals Plot",
                    "path": str(res_path),
                    "description": "Scatter plot of residuals versus predicted values.",
                    "kind": "residuals"
                })
        # Feature importances
        for m in models:
            if m.get("feature_importance"):
                fi_path = fig_dir / "feature_importance.png"
                p = save_feature_importance_bar(m["feature_importance"], fi_path)
                if p:
                    viz_records.append({
                        "id": "viz_importance",
                        "title": f"Feature Importances ({m['name']})",
                        "path": str(fi_path),
                        "description": "Feature drivers ranked by model weights.",
                        "kind": "feature_importance"
                    })
                break

    elif problem_type == "clustering":
        diags = state.get("eda_results", {}).get("clustering_diagnostics", {})
        if diags:
            elbow_path = fig_dir / "clustering_elbow_silhouette.png"
            p = save_clustering_elbow_silhouette(diags, elbow_path)
            if p:
                viz_records.append({
                    "id": "viz_elbow_silhouette",
                    "title": "Elbow and Silhouette Curves",
                    "path": str(elbow_path),
                    "description": "Inertia elbow and Silhouette scores across candidate cluster counts k.",
                    "kind": "cluster_evaluation"
                })

    elif problem_type == "time_series":
        best_m_name = state.get("comparison_results", {}).get("best_model")
        preds = state.get("predictions_payload") or {}
        if best_m_name and best_m_name in preds and target_col:
            fc_path = fig_dir / "forecast_holdout.png"
            y_train = state["train_df"][target_col].values
            y_test = state["test_df"][target_col].values
            p = save_forecast_plot(y_train, y_test, preds[best_m_name], fc_path)
            if p:
                viz_records.append({
                    "id": "viz_forecast",
                    "title": "Historical holdout forecast vs actual",
                    "path": str(fc_path),
                    "description": "Historical holdout forecasts compared with observed values; these are separate from future estimates.",
                    "kind": "forecast"
                })

    return {"visualization_records": viz_records}

