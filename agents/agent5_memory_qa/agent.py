"""Shared-workflow adapter and follow-up entry point for native DataPilot state."""
import secrets
import uuid
from core.state import DataPilotState
from models.agent5_models import QAAnswer, SecurityError
from agents.agent5_memory_qa.graph import build_memory_qa_graph
from agents.agent5_memory_qa.stores.memory_store import MemoryStore


def run_agent5(state: DataPilotState) -> dict:
    analytics = state.get("analysis_results") or {}
    if analytics.get("status") not in {"completed", "partial"}:
        return {"memory_results": {"status": "skipped", "message": "Memory needs completed analytical evidence from Agent 3."}}
    try:
        token = state.get("memory_access_token") or secrets.token_urlsafe(32)
        run_id = state.get("run_id") or (analytics.get("run_metadata") or {}).get("run_id")
        if not run_id:
            raise ValueError("The analysis must have a run_id before it can be indexed.")
        result = build_memory_qa_graph().invoke({"mode": "ingest", "run_id": run_id, "access_token": token, "source_state": dict(state)})
        info = result["memory_index_info"]
        return {"memory_results": {"status": "ready", "index": info, "warnings": info["warnings"]},
                "memory_access_token": token, "conversation_memory": []}
    except Exception as error:
        # Analytics and reporting remain available when only memory indexing fails.
        message = f"Agent 5: memory indexing failed ({type(error).__name__})."
        return {"memory_results": {"status": "error", "message": message},
                "errors": [*(state.get("errors") or []), message]}


def ask_agent5(question: str, run_id: str, access_token: str, session_id: str | None = None,
               additional_runs: dict[str, str] | None = None) -> dict:
    """Ask about one authorized saved run; never invokes the parent workflow."""
    session_id = session_id or uuid.uuid4().hex
    try:
        result = build_memory_qa_graph().invoke({"mode": "query", "run_id": run_id, "access_token": access_token,
                                                "session_id": session_id, "user_question": question,
                                                "additional_runs": additional_runs or {}})
        return result["qa_response"]
    except SecurityError:
        return QAAnswer(session_id=session_id, status="blocked", answer="This conversation does not have access to the selected run.").model_dump()
    except Exception as error:
        return QAAnswer(session_id=session_id, status="error", answer=f"Agent 5 could not process this question ({type(error).__name__}). Please retry.").model_dump()


def get_conversation(run_id: str, access_token: str, session_id: str) -> list[dict]:
    return MemoryStore().history(run_id, access_token, session_id)
