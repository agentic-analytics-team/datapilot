"""
Node 7: evaluate_and_compare.
Ranks models, selects best model with justification, builds comparison table.
"""
from typing import Any, Dict, List
from core.agent3_state import Agent3State


def evaluate_compare_node(state: Agent3State) -> Dict[str, Any]:
    """Rank models and justify best model choice."""
    a1 = state["parsed_a1"]
    a2 = state["parsed_a2"]
    models = state.get("model_records", [])
    problem_type = a1.problem_type
    primary_metric = a2.evaluation_metrics.primary
    
    if not models:
        return {
            "comparison_results": {
                "ranked_table": [],
                "best_model": "none",
                "justification": "No models successfully trained."
            }
        }
        
    ranked = []
    # Metrics where lower is better
    lower_is_better = primary_metric in ["rmse", "mae", "mape", "smape", "davies_bouldin"]
    
    for m in models:
        score = m.get("test_metrics", {}).get(primary_metric)
        if score is None:
            continue
        ranked.append({
            "model": m["name"],
            "primary_metric": primary_metric,
            "test_score": score,
            "cv_scores": m.get("cv_scores", {}),
            "test_metrics": m.get("test_metrics", {}),
            "train_time_s": m.get("train_time_s", 0.0),
            "role": m.get("role", "candidate")
        })
        
    if not ranked:
        raise ValueError(f"No model produced the requested metric '{primary_metric}'.")
    ranked = sorted(ranked, key=lambda x: x["test_score"], reverse=not lower_is_better)
    for idx, r in enumerate(ranked):
        r["rank"] = idx + 1
        
    best = ranked[0]
    best_model_name = best["model"]
    
    if problem_type == "clustering":
        chosen_k = state.get("eda_results", {}).get("chosen_k", 4)
        justification = (
            f"Selected k={chosen_k} based on multi-metric consensus (Silhouette, Davies-Bouldin, Calinski-Harabasz) "
            f"and minimum cluster size constraint (>=5%). Best clustering model '{best_model_name}' "
            f"achieved silhouette score of {best['test_score']:.4f}."
        )
    elif problem_type == "time_series":
        justification = (
            f"Selected '{best_model_name}' with holdout {primary_metric} = {best['test_score']:.4f}."
        )
    else:
        justification = (
            f"Selected '{best_model_name}' as top performer with {primary_metric} = {best['test_score']:.4f} "
            f"on holdout evaluation."
        )

    return {
        "comparison_results": {
            "ranked_table": ranked,
            "best_model": best_model_name,
            "justification": justification
        }
    }

