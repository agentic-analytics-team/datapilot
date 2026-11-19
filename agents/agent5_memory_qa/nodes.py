"""Native ingest and Q&A nodes for Agent 5's private LangGraph."""
import time
from core.agent5_config import settings
from models.agent5_models import MemoryIndexInfo, InputContractError
from agents.agent5_memory_qa.ingest.evidence import prepare_evidence
from agents.agent5_memory_qa.ingest.sanitize import sanitize_text
from agents.agent5_memory_qa.query.retrieve import retrieve
from agents.agent5_memory_qa.query.generate import generate_answer
from agents.agent5_memory_qa.query.verify import verify_answer
from agents.agent5_memory_qa.stores.memory_store import MemoryStore, validate_identifier, token_hash


def validate_input_node(state):
    validate_identifier(state.get("run_id"))
    token_hash(state.get("access_token"))
    mode = state.get("mode")
    if mode == "ingest":
        if not isinstance(state.get("source_state"), dict):
            raise InputContractError("Ingestion needs the native workflow state.")
    elif mode == "query":
        question = state.get("user_question")
        if not isinstance(question, str) or not question.strip() or len(question) > settings.MAX_QUESTION_CHARS:
            raise InputContractError(f"Enter a question between 1 and {settings.MAX_QUESTION_CHARS} characters.")
        validate_identifier(state.get("session_id"))
    else:
        raise InputContractError("Agent 5 mode must be ingest or query.")
    return {}


def prepare_memory_node(state):
    chunks, facts, warnings = prepare_evidence(state["source_state"], state["run_id"])
    return {"chunks": chunks, "facts": facts, "warnings": warnings}


def persist_memory_node(state):
    revision, changed = MemoryStore().replace_run(state["run_id"], state["access_token"], state["chunks"], state["facts"], state["warnings"])
    import os
    diagnostics={"embedder":"tfidf","vector_store":"sqlite","warnings":[]}
    if os.getenv("AGENT5_VECTOR_BACKEND","sqlite")=="chroma" or os.getenv("AGENT5_EMBEDDINGS","local")=="gemini":
        from agents.agent5_memory_qa.stores.chroma_store import semantic_scores,backend_status
        semantic_scores("Index analytical evidence",state["chunks"])
        diagnostics=backend_status.get()
    info = MemoryIndexInfo(run_id=state["run_id"], namespace=state["run_id"], embedder_id="tfidf-bm25-rrf-mmr",
                           n_chunks=len(state["chunks"]), n_facts=len(state["facts"]), warnings=state["warnings"],
                           content_hashes_added=[c.metadata.content_hash for c in state["chunks"]] if changed else [])
    return {"memory_index_info": {**info.model_dump(), "revision": revision, "changed": changed,"vector_backend":diagnostics}}


def load_context_node(state):
    store = MemoryStore()
    chunks, warnings, revision = store.load_run(state["run_id"], state["access_token"])
    history = store.history(state["run_id"], state["access_token"], state["session_id"])
    additional = state.get("additional_runs") or {}
    if len(additional) > 3:
        raise InputContractError("Select at most three additional runs for an explicit comparison.")
    revisions = {}
    for run, token in additional.items():
        other, notes, rev = store.load_run(run, token)
        chunks.extend(other)
        warnings.extend(notes)
        revisions[run] = rev
    return {"chunks": chunks, "warnings": list(dict.fromkeys(warnings)), "history": history,
            "evidence_revision": revision, "additional_revisions": revisions}


def retrieve_node(state):
    query = sanitize_text(state["user_question"].strip())
    # Resolve short, referential follow-ups from the last user question. Previous
    # answers are never introduced as authoritative evidence.
    from agents.agent5_memory_qa.query.rewrite import rewrite_query
    query = rewrite_query(query, state["history"])
    from agents.agent5_memory_qa.query.generate import classify_question
    classification=classify_question(query)
    if classification and not (classification=="out_of_scope" and state.get("additional_runs")):
        return {"rewritten_query":query,"retrieved_chunks":[],"retrieval_diagnostics":[]}
    from collections import defaultdict
    from agents.agent5_memory_qa.stores.fact_store import FactStore
    groups = defaultdict(list)
    for chunk in state["chunks"]:
        groups[chunk.metadata.run_id].append(chunk)
    ranked = []
    diagnostics=[]
    for run, chunks in groups.items():
        found = retrieve(query, chunks, settings.TOP_K)
        from agents.agent5_memory_qa.stores.chroma_store import backend_status
        diagnostics.append({"run_id":run,**backend_status.get()})
        credentials = {state["run_id"]: state["access_token"], **(state.get("additional_runs") or {})}
        facts = FactStore().query(run, credentials[run], query)
        fact_texts = {f.text for f in facts}
        # Facts rank candidate source chunks, never invent citation IDs.
        found = [(c,s + (.08 if c.text in fact_texts else 0)) for c,s in found]
        ranked.extend(found)
    return {"rewritten_query": query, "retrieved_chunks": ranked,"retrieval_diagnostics":diagnostics}


def answer_node(state):
    start = time.perf_counter()
    answer = generate_answer(state["rewritten_query"], state["retrieved_chunks"], state["session_id"], state["warnings"], bool(state.get("additional_runs")))
    answer = verify_answer(answer, state["retrieved_chunks"], state["rewritten_query"])
    for info in state.get("retrieval_diagnostics") or []:
        answer.run_metadata.warnings.extend(info.get("warnings") or [])
    answer.run_metadata.warnings=list(dict.fromkeys(answer.run_metadata.warnings))
    if any(info.get("embedder")=="gemini" for info in state.get("retrieval_diagnostics") or []):
        answer.run_metadata.embedder_id="gemini-bm25-rrf-mmr"
    answer.run_metadata.latency_ms = (time.perf_counter() - start) * 1000
    return {"qa_response": answer.model_dump()}


def save_turn_node(state):
    response = MemoryStore().append_turn(state["run_id"], state["access_token"], state["session_id"],
                                        sanitize_text(state["user_question"]), state["qa_response"], state["evidence_revision"],
                                        state.get("additional_runs"), state.get("additional_revisions"))
    return {"qa_response": response}
