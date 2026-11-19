"""Exact excerpt verification against retrieved, authorized source chunks."""
from models.agent5_models import QAAnswer


def verify_answer(answer: QAAnswer, retrieved, query: str | None = None) -> QAAnswer:
    if answer.status != "answered":
        return answer
    sources = {chunk.chunk_id: chunk for chunk, _ in retrieved}
    excerpts = []
    for citation in answer.citations:
        chunk = sources.get(citation.chunk_id)
        if chunk is None or citation.run_id != chunk.metadata.run_id or citation.source_type != chunk.metadata.source_type:
            return _reject(answer)
        if query:
            from .grade import eligible
            if not eligible(chunk, query):
                return _reject(answer)
        excerpts.append(f"{chunk.text} [{chunk.chunk_id}]")
    # No invented citation IDs, arithmetic, ignored small counts, ignored years,
    # or numbers borrowed from unrelated facts can pass this check.
    if not excerpts or answer.answer != "\n\n".join(excerpts):
        return _reject(answer)
    answer.numbers_verified = True
    return answer


def _reject(answer: QAAnswer) -> QAAnswer:
    return QAAnswer(session_id=answer.session_id, status="not_in_context",
                    answer="I could not verify an answer against the retrieved evidence.",
                    run_metadata=answer.run_metadata)
