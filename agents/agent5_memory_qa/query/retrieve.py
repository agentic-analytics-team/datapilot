"""Deterministic hybrid TF-IDF / lexical retrieval over one authorized run."""
import re
from collections import Counter
from functools import lru_cache
import math
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from models.agent5_models import Chunk
from core.query_intent import canonical

ALIASES = {"sales": "revenue", "predicted": "forecast", "prediction": "forecast", "predictions": "forecast",
           "predict": "forecast", "forecasting": "forecast", "recommend": "recommendations",
           "recommended": "recommendations", "actions": "recommendations", "average": "mean",
           "auc": "rocauc", "limitations": "limitations", "warning": "warnings",
           "risks": "limitations", "caveats": "limitations", "reliable": "limitations",
           "performance": "metrics", "accurate": "metrics", "error": "metrics"}
STOPWORDS = set(ENGLISH_STOP_WORDS) | {"analysis", "dataset", "data", "agent", "result", "results", "tell", "does", "did", "please", "saved", "current", "recorded", "explain", "show", "give", "value", "values", "evidence", "showing", "generate", "generated", "ordered", "sold", "order", "expect", "during", "percentage", "percent", "inr", "usd", "brl", "eur", "observed", "computed", "finding", "findings"}


def normalize(text: str) -> str:
    text = canonical(text)
    text = re.sub(r"\b(?:selected|chosen|winning|best[- ]performing)\s+model\b", "best model", text, flags=re.I)
    text = re.sub(r"\bmodel\s+(?:(?:was|is|has been)\s+)?(?:selected|chosen)\b", "best model", text, flags=re.I)
    text = re.sub(r"['’]s\b", "", text.lower())
    text = re.sub(r"\broc[_ -]?auc\b", "rocauc", text)
    text = re.sub(r"\br2\b|\br[- ]squared\b", "rsquared", text)
    text = re.sub(r"\bp[_ -]?value\b", "pvalue", text)
    # Keep dates/decimals together for specificity checks, split column names too.
    words = re.findall(r"[a-z]+|\d+(?:[.-]\d+)*", text.replace("_", " "))
    return " ".join(ALIASES.get(w, w) for w in words)


def terms(text: str) -> set[str]:
    return {w for w in normalize(text).split() if len(w) > 1 or w.isdigit()} - STOPWORDS


def retrieve(query: str, chunks: list[Chunk], top_k: int = 6):
    from agents.agent5_memory_qa.stores.chroma_store import semantic_scores, backend_status
    backend_status.set({"embedder":"tfidf","vector_store":"sqlite","warnings":[]})
    if not chunks or not terms(query):
        return []
    semantic_all=semantic_scores(query,chunks)
    semantic_by_id={c.chunk_id:float(s) for c,s in zip(chunks,semantic_all)} if semantic_all is not None else {}
    qterms = terms(query)
    if "recommendations" in qterms:
        chunks = [c for c in chunks if "recommendations" in str(c.metadata.section_path).lower()]
    elif qterms & {"limitations", "warnings"}:
        chunks = [c for c in chunks if c.metadata.source_type == "limitation"]
    elif "forecast" in qterms or {"best", "model"} <= qterms:
        chunks = [c for c in chunks if c.metadata.source_type == "analytics"]
    if not chunks:
        return []
    corpus = [normalize(f"{c.metadata.section_path} {c.text}") for c in chunks]
    try:
        vectorizer, matrix = _index(tuple(corpus))
        scores = cosine_similarity(vectorizer.transform([normalize(query)]), matrix)[0]
    except ValueError:
        return []
    semantic = np.asarray([semantic_by_id[c.chunk_id] for c in chunks]) if semantic_by_id else None
    if semantic is not None:
        scores = .5 * scores + .5 * semantic
    # Sparse BM25 and vector similarities contribute separate ranks (RRF).
    bm25 = _bm25(qterms, corpus)
    dense_order = sorted(range(len(chunks)), key=lambda i: (-scores[i], chunks[i].chunk_id))
    sparse_order = sorted(range(len(chunks)), key=lambda i: (-bm25[i], chunks[i].chunk_id))
    fused = np.zeros(len(chunks))
    for order, values in [(dense_order, scores), (sparse_order, bm25)]:
        for rank, i in enumerate(order, 1):
            if values[i] > 0:
                fused[i] += 1 / (60 + rank)
    ranked = []
    metrics = re.findall(r"\b(?:mae|rmse|mape|smape|r2|accuracy|precision|recall|f1|roc[_ -]?auc|p[_ -]?value)\b", query, re.I)
    for i, chunk in enumerate(chunks):
        overlap = len(qterms & terms(corpus[i])) / len(qterms)
        if overlap == 0 or scores[i] == 0:
            continue
        # Authoritative measurements lead metric questions; report advice leads recommendations.
        boost = 0.0
        if "recommendations" in qterms and "recommendations" in str(chunk.metadata.section_path).lower():
            boost = .45
        elif chunk.metadata.source_type == "analytics":
            boost = .08
            # A mention of "lowest MAE" is not the MAE value itself.
            if any(re.search(rf"\b{re.escape(metric)}\s*[:=]\s*[-+]?\d", chunk.text, re.I) for metric in metrics):
                boost += .5
            if {"forecast", "total"} <= qterms and str(chunk.metadata.section_path) == "Future forecast estimate total":
                boost += .35
            if "correlation" in qterms and "coefficient:" in chunk.text:
                boost += .5
        score = .35 * float(scores[i]) + .25 * overlap + .4 * float(fused[i] * 30.5) + boost
        ranked.append((i, score))
    # MMR avoids spending the context budget on duplicate summaries of a value.
    candidates = sorted(ranked, key=lambda pair: (-pair[1], chunks[pair[0]].chunk_id))[:max(30, top_k * 5)]
    selected: list[tuple[int, float]] = []
    while candidates and len(selected) < top_k:
        def marginal(pair):
            i, score = pair
            similarity = max((float(cosine_similarity(matrix[i], matrix[j])[0,0]) for j,_ in selected), default=0)
            return .85 * score - .15 * similarity
        chosen = max(candidates, key=lambda pair: (marginal(pair), -pair[0]))
        selected.append(chosen)
        candidates.remove(chosen)
    return [(chunks[i], score) for i, score in selected]


@lru_cache(maxsize=16)
def _index(corpus):
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=8192)
    return vectorizer, vectorizer.fit_transform(corpus)


def _bm25(query_terms, corpus):
    counts = [Counter(text.split()) for text in corpus]
    lengths = [sum(c.values()) for c in counts]
    average = sum(lengths) / max(1, len(lengths))
    result = np.zeros(len(corpus))
    for term in query_terms:
        frequency = sum(term in c for c in counts)
        inverse = math.log(1 + (len(corpus)-frequency+.5)/(frequency+.5))
        for i, count in enumerate(counts):
            tf = count[term]
            if tf:
                result[i] += inverse * tf * 2.5 / (tf + 1.5 * (.25 + .75 * lengths[i]/max(average,1)))
    return result
