"""Grounded excerpts only: no fixture-specific facts or uncited model prose."""
import re
from models.agent5_models import Chunk, Citation, QAAnswer, QAStatus, NeedsNewAnalysis, RetrievedContext, RunMetadata
from agents.agent5_memory_qa.query.retrieve import terms
from agents.agent5_memory_qa.query.grade import eligible
from agents.agent5_memory_qa.security.injection import detect_user_injection, detect_sql_injection


def classify_question(query: str) -> QAStatus | None:
    if detect_user_injection(query)[0] or detect_sql_injection(query):
        return "blocked"
    if re.search(r"\b(retrain|recompute|recalculate|train|fit)\b|\b(run|perform)\s+(a\s+)?(new|another)\b", query, re.I):
        return "needs_new_analysis"
    if re.search(r"\b(compare|other|previous|all)\b.{0,30}\b(runs?|datasets?|analyses)\b", query, re.I):
        return "out_of_scope"
    return None


def generate_answer(query: str, retrieved, session_id: str, warnings: list[str], allow_comparison: bool = False) -> QAAnswer:
    status = classify_question(query)
    if status == "out_of_scope" and allow_comparison:
        status = None
    messages = {"blocked": "I can answer questions about saved analytical evidence. Requests to reveal secrets or override instructions are blocked.",
                "needs_new_analysis": "This needs a new analysis. Enter that question in the business question field and select Analyze Dataset.",
                "out_of_scope": "This conversation can access only the current analysis run. Open the relevant analysis to ask about it."}
    meta = RunMetadata(embedder_id="tfidf-bm25-rrf-mmr", llm_used="extractive", warnings=warnings)
    if status:
        return QAAnswer(session_id=session_id, status=status, answer=messages[status], run_metadata=meta,
                        needs_new_analysis=NeedsNewAnalysis(suggested_question=query) if status == "needs_new_analysis" else None)
    if len(terms(query)) == 0 or query.strip().lower() in {"why", "how", "what", "explain", "it", "that"}:
        return QAAnswer(session_id=session_id, status="clarification_needed", answer="Which finding, metric, forecast or recommendation would you like to discuss?",
                        clarification_question="Which result do you mean?", run_metadata=meta)
    if {"best","model"} <= terms(query) and any(re.search(r"best_model\s*:\s*(none|null|unknown)\b",c.text,re.I) for c,_ in retrieved):
        return QAAnswer(session_id=session_id,status="needs_new_analysis",
                        answer="No model was successfully trained in this analysis. Run a predictive analysis to compare models.",
                        needs_new_analysis=NeedsNewAnalysis(suggested_question=query),run_metadata=meta)
    retrieved = [(c,s) for c,s in retrieved if eligible(c, query)]
    concepts = {t for t in terms(query) if not re.search(r"\d", t)}
    if allow_comparison:
        concepts -= {"compare", "comparison", "previous", "other", "runs", "run", "analyses", "both"}
    selected: list[tuple[Chunk, float]] = []
    remaining = set(concepts)
    for chunk, score in retrieved:
        covered = terms(chunk.text + " " + str(chunk.metadata.section_path)) & remaining
        if covered or not selected:
            selected.append((chunk, score))
            remaining -= covered
        if len(selected) == 3 or not remaining:
            break
    # A request for limitations is naturally plural; show several source notes.
    if concepts & {"limitations", "warnings"}:
        selected = list(retrieved[:3])
    if allow_comparison:
        per_run = {}
        for c,s in retrieved:
            if c.metadata.run_id not in per_run:
                per_run[c.metadata.run_id] = (c,s)
        selected = list(per_run.values())
    # Require every explicit date, year, identifier or numeric value to appear in
    # retrieved evidence; a Q1 forecast must never answer a request for 2028.
    specific = re.findall(r"\b\d+(?:[.-]\d+)*\b|\bQ[1-4]\b", query, re.I)
    evidence = " ".join(c.text for c, _ in selected)
    # Lexical similarity alone can match "revenue" for an uncomputed country.
    # Every substantive query concept must occur in retrieved evidence.
    unsupported = concepts - terms(evidence + " " + " ".join(str(c.metadata.section_path) for c, _ in selected))
    missing = [s for s in specific if not re.search(rf"(?<!\w){re.escape(s)}(?!\w)", evidence, re.I)
               and not (re.fullmatch(r"Q[1-4]", s, re.I) and _quarter_present(s, evidence))]
    if missing or unsupported or not selected or selected[0][1] < .18:
        forecast = bool(re.search(r"\b(predict|forecast|estimate|calculate|compute)\w*\b", query, re.I))
        return QAAnswer(session_id=session_id, status="needs_new_analysis" if forecast else "not_in_context",
                        answer="The saved evidence does not contain this result. Run a new analysis to compute it." if forecast else "I could not find that information in this analysis's saved evidence.",
                        needs_new_analysis=NeedsNewAnalysis(suggested_question=query) if forecast else None, run_metadata=meta)
    from .llm import select_evidence
    selected = select_evidence(query, selected, meta)
    citations, lines = [], []
    for chunk, score in selected:
        citations.append(Citation(chunk_id=chunk.chunk_id, source_type=chunk.metadata.source_type,
                                  run_id=chunk.metadata.run_id, section=chunk.metadata.section_path, snippet=chunk.text))
        # Exact source excerpts make both numbers and attribution independently verifiable.
        lines.append(f"{chunk.text} [{chunk.chunk_id}]")
    return QAAnswer(session_id=session_id, status="answered", answer="\n\n".join(lines), citations=citations,
                    retrieved_context=[RetrievedContext(chunk_id=c.chunk_id, score=s, retriever="rrf-mmr") for c, s in retrieved],
                    numbers_verified=False, run_metadata=meta,
                    suggested_followups=["What are the limitations?", "What does the report recommend?"])


def _quarter_present(quarter: str, text: str) -> bool:
    # Use forecast interval, not a year or quarter assumed from the question.
    n = int(quarter[-1])
    month = 3 * n - 2
    return bool(re.search(rf"forecast_start: \d{{4}}-{month:02d}-01", text))
