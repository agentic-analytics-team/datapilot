"""Optional persistent vector index; SQLite authorization remains authoritative."""
from functools import lru_cache
import hashlib
import os
from contextvars import ContextVar
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from core.agent5_config import settings
from agents.agent5_memory_qa.embeddings import dense_vectors

backend_status: ContextVar[dict] = ContextVar("agent5_backend_status",default={})


@lru_cache(maxsize=4)
def client(path):
    import chromadb
    from chromadb.config import Settings
    return chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))


def semantic_scores(query, chunks):
    backend_status.set({"embedder":"tfidf","vector_store":"sqlite","warnings":[]})
    backend = os.getenv("AGENT5_VECTOR_BACKEND", "sqlite").lower()
    if backend != "chroma" and os.getenv("AGENT5_EMBEDDINGS", "local").lower() != "gemini":
        return None
    if len({c.metadata.run_id for c in chunks}) != 1:
        raise ValueError("A vector search must be scoped to one authorized run.")
    original = chunks
    chunks = sorted(chunks,key=lambda c:c.chunk_id)
    documents, question, embedder = dense_vectors(query, chunks)
    backend_status.set({**backend_status.get(),"embedder":embedder})
    scores = cosine_similarity(question, documents)[0]
    if backend == "chroma":
        try:
            embedding_model = os.getenv("GEMINI_EMBEDDING_MODEL", "") if embedder == "gemini" else "tfidf-unigram-bigram-512"
            fingerprint = hashlib.sha256((embedder+":"+embedding_model+"\n"+"\n".join(c.chunk_id+c.metadata.content_hash for c in chunks)).encode()).hexdigest()
            run = hashlib.sha256(chunks[0].metadata.run_id.encode()).hexdigest()[:16]
            collection = client(str(settings.MEMORY_DIR / "chroma")).get_or_create_collection(
                name=f"dp_{run}_{fingerprint[:16]}", embedding_function=None,
                metadata={"run_id": chunks[0].metadata.run_id, "embedder_id": embedder, "fingerprint": fingerprint})
            if collection.count() != len(chunks):
                for start in range(0,len(chunks),128):
                    batch = chunks[start:start+128]
                    collection.upsert(ids=[c.chunk_id for c in batch], documents=[c.text for c in batch],
                                      embeddings=documents[start:start+128].tolist())
            result = collection.query(query_embeddings=question.tolist(), n_results=min(30,len(chunks)), include=["distances"])
            found = dict(zip(result["ids"][0], result["distances"][0]))
            scores = np.array([1/(1+found[c.chunk_id]) if c.chunk_id in found else 0 for c in chunks])
            backend_status.set({**backend_status.get(),"vector_store":"chroma"})
        except Exception as error:
            # Optional index failure does not erase the authorized local evidence.
            info=backend_status.get()
            backend_status.set({**info,"warnings":[*info.get("warnings",[]),f"Chroma vector index unavailable ({type(error).__name__}); authorized local vectors were used."]})
    by_id={chunk.chunk_id:float(score) for chunk,score in zip(chunks,scores)}
    return np.asarray([by_id[c.chunk_id] for c in original])
