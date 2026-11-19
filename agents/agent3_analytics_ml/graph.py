"""
LangGraph Subgraph Builder for Agent 3.
Exports build_analytics_ml_graph().
"""
import time
from datetime import datetime, timezone
from langgraph.graph import StateGraph, START, END

from core.agent3_state import Agent3State
from .nodes.validate_input import validate_input_node
from .nodes.load_and_finalize import load_and_finalize_node
from .nodes.plan_to_tasks import plan_to_tasks_node
from .nodes.run_eda import run_eda_node
from .nodes.run_stats import run_stats_node
from .nodes.train_models import train_models_node
from .nodes.evaluate_compare import evaluate_compare_node
from .nodes.generate_viz import generate_viz_node
from .nodes.narrate_results import narrate_results_node
from .nodes.assemble_persist import assemble_persist_node
from .nodes.execute_plan import execute_plan_node, finalize_plan_node
from .nodes.forecast_future import forecast_future_node


def init_runtime_node(state: Agent3State) -> Agent3State:
    """Initialize timing and state tracking."""
    return {
        "start_time": datetime.now(timezone.utc).isoformat(),
        "start_perf": time.time(),
        "errors": list(state.get("errors", [])),
        "warnings": list(state.get("warnings", []))
    }


def build_analytics_ml_graph():
    """Construct and compile the private Agent 3 analytics workflow."""
    graph = StateGraph(Agent3State)
    
    # Register nodes
    graph.add_node("init_runtime", init_runtime_node)
    graph.add_node("validate_input", validate_input_node)
    graph.add_node("execute_plan", execute_plan_node)
    graph.add_node("finalize_plan", finalize_plan_node)
    graph.add_node("load_and_finalize", load_and_finalize_node)
    graph.add_node("plan_to_tasks", plan_to_tasks_node)
    graph.add_node("run_eda", run_eda_node)
    graph.add_node("run_stats", run_stats_node)
    graph.add_node("train_models", train_models_node)
    graph.add_node("evaluate_compare", evaluate_compare_node)
    graph.add_node("forecast_future", forecast_future_node)
    graph.add_node("generate_viz", generate_viz_node)
    graph.add_node("narrate_results", narrate_results_node)
    graph.add_node("assemble_persist", assemble_persist_node)
    
    # Linear and fan-out/fan-in edges
    graph.add_edge(START, "init_runtime")
    graph.add_edge("init_runtime", "validate_input")
    graph.add_edge("validate_input", "execute_plan")
    graph.add_edge("execute_plan", "load_and_finalize")
    graph.add_edge("load_and_finalize", "plan_to_tasks")
    graph.add_edge("plan_to_tasks", "run_eda")
    graph.add_edge("run_eda", "run_stats")
    graph.add_edge("run_stats", "train_models")
    graph.add_edge("train_models", "evaluate_compare")
    graph.add_edge("evaluate_compare", "forecast_future")
    graph.add_edge("forecast_future", "generate_viz")
    graph.add_edge("generate_viz", "finalize_plan")
    graph.add_edge("finalize_plan", "narrate_results")
    graph.add_edge("narrate_results", "assemble_persist")
    graph.add_edge("assemble_persist", END)
    
    return graph.compile()
