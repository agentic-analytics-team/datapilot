"""
Node 10: assemble_and_persist.
Sanitizes all NumPy objects into native Python types,
persists outputs/<run_id>/{results.json, models/, figures/, predictions.csv, log.txt},
and writes state['analytics_results'].
"""
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict
import joblib
import pandas as pd
import numpy as np
import sklearn

from core.agent3_state import Agent3State
from core.agent3_config import settings
from models.agent3_models import (
    AnalyticsResults,
    RunMetadata,
    convert_numpy_types
)


def assemble_persist_node(state: Agent3State) -> Dict[str, Any]:
    """Compile and serialize all artifacts to disk."""
    run_id = state.get("run_id", "run_default")
    out_dir = settings.OUTPUT_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    
    start_time_iso = state.get("start_time", datetime.now(timezone.utc).isoformat())
    start_perf = state.get("start_perf", time.time())
    duration_s = round(time.time() - start_perf, 2)
    end_time_iso = datetime.now(timezone.utc).isoformat()
    
    # 1. Save trained models to joblib
    models_meta = []
    for m in state.get("model_records", []):
        m_copy = {k: v for k, v in m.items() if k not in ["pipeline", "y_pred", "y_prob", "labels"]}
        if "pipeline" in m:
            art_path = models_dir / f"{m['name']}.joblib"
            joblib.dump(m["pipeline"], art_path)
            m_copy["artifact_path"] = str(art_path)
        models_meta.append(m_copy)

    # 2. Save predictions CSV and preview
    predictions_meta = None
    preds = state.get("predictions_payload")
    if preds:
        pred_df = pd.DataFrame()
        target_col = state.get("target_column")
        if target_col and target_col in state.get("test_df", pd.DataFrame()).columns:
            pred_df["actual"] = state["test_df"][target_col].values
        elif state.get("parsed_a1") and state["parsed_a1"].problem_type == "clustering":
            pred_df["row_index"] = state["test_df"].index.to_list()
            
        for k, v in preds.items():
            if hasattr(v, "__len__") and len(v) == len(pred_df):
                pred_df[f"pred_{k}"] = v
                
        if len(pred_df) > 0:
            pred_path = out_dir / "predictions.csv"
            pred_df.to_csv(pred_path, index=False)
            preview_rows = pred_df.head(5).to_dict(orient="records")
            predictions_meta = {
                "path": str(pred_path),
                "preview": convert_numpy_types(preview_rows)
            }

    # 3. Construct RunMetadata
    # Ensure no secrets written to metadata!
    run_metadata = {
        "run_id": run_id,
        "scenario": state.get("scenario"),
        "timestamp_start": start_time_iso,
        "timestamp_end": end_time_iso,
        "duration_seconds": duration_s,
        "random_seed": settings.RANDOM_SEED,
        "library_versions": {
            "pandas": str(pd.__version__),
            "numpy": str(np.__version__),
            "scikit_learn": str(sklearn.__version__)
        },
        "llm_model_used": (state.get("llm_calls") or [{}])[-1].get("model", "rule_based"),
        "llm_token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "warnings": state.get("warnings", [])
    }

    # 4. Construct final AnalyticsResults payload
    results_payload = {
        "eda": state.get("eda_results", {}),
        "statistical_results": state.get("statistical_results", []),
        "models": models_meta,
        "model_comparison": state.get("comparison_results", {}),
        "predictions": predictions_meta,
        "visualizations": state.get("visualization_records", []),
        "run_metadata": run_metadata,
        "narration": state.get("narration_text"),
        "errors": state.get("errors", []),
        "warnings": state.get("warnings", [])
    }

    results_payload["step_results"] = state.get("step_results", [])
    results_payload["analysis_plan"] = state.get("source_plan")
    future = state.get('future_forecast')
    if future:
        future = dict(future)
        forecast_path = out_dir / 'future_forecast.csv'
        pd.DataFrame(future['records']).to_csv(forecast_path, index=False)
        future['path'] = str(forecast_path)
    results_payload['future_forecast'] = future
    results_payload["status"] = "partial" if state.get("errors") else "completed"
    # Deep NumPy sanitization
    sanitized_results = convert_numpy_types(results_payload)
    
    # Validate with Pydantic
    validated_results = AnalyticsResults.model_validate(sanitized_results)
    sanitized_results = validated_results.model_dump()
    
    # Save results.json
    results_json_path = out_dir / "results.json"
    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(sanitized_results, f, indent=2, allow_nan=False)

    # Save log.txt
    log_path = out_dir / "log.txt"
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"Agent 3 Run Log: {run_id}\n")
        f.write(f"Scenario: {state.get('scenario')}\n")
        f.write(f"Duration: {duration_s}s\n")
        f.write(f"Errors: {len(state.get('errors', []))}\n")
        f.write(f"Warnings: {len(state.get('warnings', []))}\n")
        for w in state.get("warnings", []):
            f.write(f"  [WARN] {w}\n")

    return {
        "analytics_results": sanitized_results
    }
