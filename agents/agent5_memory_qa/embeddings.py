"""Optional Gemini semantic embeddings and local TF-IDF fallback, without pickle."""
from functools import lru_cache
import hashlib
import json
import os
import re
from pathlib import Path
import urllib.request
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from core.agent5_config import settings


def gemini_vectors(texts, *, query=False):
    model = os.getenv("GEMINI_EMBEDDING_MODEL", "")
    key = os.getenv("GEMINI_API_KEY", "")
    if not key or not re.fullmatch(r"[a-zA-Z0-9._-]+", model):
        raise ValueError("Configure GEMINI_API_KEY and GEMINI_EMBEDDING_MODEL for semantic embeddings.")
    vectors = []
    for start in range(0, len(texts), 64):
        payload = {"requests": [{"model": f"models/{model}", "content": {"parts": [{"text": t}]},
                                  "taskType": "RETRIEVAL_QUERY" if query else "RETRIEVAL_DOCUMENT",
                                  "outputDimensionality": 768} for t in texts[start:start+64]]}
        request = urllib.request.Request(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents",
                                         data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json", "x-goog-api-key": key})
        with urllib.request.urlopen(request, timeout=8) as response:
            vectors.extend(item["values"] for item in json.load(response)["embeddings"])
    array = np.asarray(vectors, dtype=np.float32)
    if len(array) != len(texts) or array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError("The embedding service returned invalid vectors.")
    return array


@lru_cache(maxsize=8)
def local_vectors(texts):
    vectorizer = TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, max_features=512)
    matrix = vectorizer.fit_transform(texts).toarray().astype(np.float32)
    return vectorizer, matrix


def dense_vectors(query, chunks):
    texts = tuple(c.text for c in chunks)
    mode = os.getenv("AGENT5_EMBEDDINGS", "local").lower()
    if mode == "gemini":
        fingerprint = hashlib.sha256((os.getenv("GEMINI_EMBEDDING_MODEL", "")+"\n"+"\n".join(texts)).encode()).hexdigest()
        path = settings.MEMORY_DIR / "vectors" / f"{fingerprint}.json"
        try:
            if path.exists():
                documents = np.asarray(json.loads(path.read_text()), dtype=np.float32)
            else:
                documents = gemini_vectors(list(texts))
                path.parent.mkdir(parents=True, exist_ok=True)
                # JSON contains only numbers and never executable serialized objects.
                temporary = path.with_suffix(f".{__import__('uuid').uuid4().hex}.tmp")
                temporary.write_text(json.dumps(documents.tolist()))
                os.replace(temporary, path)
            question = gemini_vectors([query], query=True)
            if documents.ndim != 2 or len(documents) != len(chunks) or documents.shape[1] != question.shape[1] or not np.isfinite(documents).all():
                raise ValueError("Cached semantic vectors do not match this corpus.")
            return documents, question, "gemini"
        except Exception as error:
            # Degrade the whole query to one embedding space; never mix spaces.
            from agents.agent5_memory_qa.stores.chroma_store import backend_status
            info=backend_status.get()
            backend_status.set({**info,"warnings":[*info.get("warnings",[]),f"Gemini embeddings unavailable ({type(error).__name__}); local TF-IDF was used."]})
    vectorizer, documents = local_vectors(texts)
    return documents, vectorizer.transform([query]).toarray().astype(np.float32), "tfidf"
