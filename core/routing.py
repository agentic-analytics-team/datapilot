"""Conditional workflow transitions and explicit terminal handlers."""
import time
from agents.agent5_memory_qa.ingest.sanitize import sanitize_text


def guarded(node, name):
    def call(state):
        start = time.perf_counter()
        try:
            updates = node(state)
        except Exception as exc:
            message = sanitize_text(f"{name}: {type(exc).__name__}: {exc}")[:700]
            updates = {"errors": [*(state.get("errors") or []), message], "failed_agent": name}
        updates["agent_timings"] = {**(state.get("agent_timings") or {}), name: time.perf_counter()-start}
        if name == "agent5":
            memory_failed = updates.get("failed_agent") == name or (updates.get("memory_results") or {}).get("status") == "error"
            partial = any((state.get(field) or {}).get("status") == "partial" for field in ["analysis_results", "report_results"])
            updates["workflow_status"] = "error" if memory_failed else ("partial" if partial else "completed")
        return updates
    return call


def route_after_agent1(state):
    return "agent2" if state.get("dataset_profile") and state.get("question_analysis") and not state.get("failed_agent") else "error_handler"


def route_after_agent2(state):
    status = (state.get("analysis_plan") or {}).get("status")
    if status == "needs_clarification":
        return "clarification_handler"
    return "agent3" if status == "ready" else "error_handler"


def route_after_agent3(state):
    return "agent4" if (state.get("analysis_results") or {}).get("status") in {"completed", "partial"} else "error_handler"


def route_after_agent4(state):
    return "agent5" if (state.get("report_results") or {}).get("status") in {"completed", "partial"} else "error_handler"


def terminal_updates(state, status, message):
    updates = {"workflow_status": status, "clarification_questions": (state.get("analysis_plan") or {}).get("clarification_questions") or []}
    for field in ["analysis_results", "report_results", "memory_results"]:
        if not state.get(field):
            updates[field] = {"status": "skipped", "message": message, "warnings": [message]}
    return updates


def error_handler(state):
    updates = terminal_updates(state, "error", "A required upstream stage failed. Review the error and retry.")
    updates["errors"] = state.get("errors") or ["The workflow did not produce valid upstream output."]
    return updates


def clarification_handler(state):
    return terminal_updates(state, "needs_clarification", "Clarify the business question before running analytics.")
