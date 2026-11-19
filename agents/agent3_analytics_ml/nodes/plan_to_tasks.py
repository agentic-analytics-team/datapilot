"""
Node 3: plan_to_tasks.
Records deterministic tasks from the validated upstream plan.
"""
from typing import Any, Dict
from core.agent3_state import Agent3State
from ..llm import generate_deterministic_task_plan


def plan_to_tasks_node(state: Agent3State) -> Dict[str, Any]:
    """Convert analysis plan into concrete tasks."""
    a2_dict = state["agent2_output"]
    tasks = generate_deterministic_task_plan(a2_dict)
    meta = {"provider": "deterministic", "model": "rule_based"}
    
    llm_calls = list(state.get("llm_calls", []))
    llm_calls.append({"node": "plan_to_tasks", **meta})
    
    return {
        "task_plan": tasks,
        "llm_calls": llm_calls
    }

