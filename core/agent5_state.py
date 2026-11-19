"""Private LangGraph state: follow-up questions never re-execute Agents 1–4."""
from typing import Any, Literal, TypedDict


class MemoryQAState(TypedDict, total=False):
    mode: Literal["ingest", "query"]
    run_id: str
    access_token: str
    session_id: str
    user_question: str
    source_state: dict[str, Any]
    chunks: list[Any]
    facts: list[Any]
    warnings: list[str]
    memory_index_info: dict[str, Any]
    rewritten_query: str
    history: list[dict[str, Any]]
    retrieved_chunks: list[Any]
    qa_response: dict[str, Any]
    evidence_revision: int
    additional_runs: dict[str, str]
    additional_revisions: dict[str, int]
    retrieval_diagnostics: list[dict[str, Any]]
