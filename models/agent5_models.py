"""Pydantic schemas and data contracts for Agent 5 (Memory & Q&A)."""

from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, ConfigDict, Field, field_validator


class InputContractError(ValueError):
    """Raised when input state fails data contract validation."""
    pass


class SecurityError(PermissionError):
    """Raised on path traversal or security violations."""
    pass


class StoreCorruptionError(RuntimeError):
    """Raised when persistent memory store is truncated or corrupt."""
    pass


# -----------------------------------------------------------------------------
# Upstream Agent Models
# -----------------------------------------------------------------------------

# Upstream contracts live in agent3_models.py and agent4_models.py. The draft's
# duplicate Agent1/Agent4 schemas were incompatible with those native contracts.


# -----------------------------------------------------------------------------
# Structured Facts & Chunks
# -----------------------------------------------------------------------------

class FactItem(BaseModel):
    model_config = ConfigDict(extra="ignore")
    key: str  # kind|subject|metric|split
    kind: str
    subject: str
    metric: str
    split: str
    value: Optional[float] = None
    unit: Optional[str] = None
    text: str
    source_path: Optional[str] = None


class ChunkMetadata(BaseModel):
    model_config = ConfigDict(extra="ignore")
    chunk_id: str
    run_id: str
    scenario: Optional[str] = None
    source_type: str  # report_section|finding|insight|recommendation|stat_test|model_result|eda_fact|viz_caption|business_context
    section_path: Optional[str] = None
    has_numbers: bool = False
    content_hash: str
    created_at: str
    schema_version: str = "1.0"
    supersedes: Optional[str] = None


class Chunk(BaseModel):
    model_config = ConfigDict(extra="ignore")
    chunk_id: str
    text: str
    metadata: ChunkMetadata


# -----------------------------------------------------------------------------
# Output Contract Models
# -----------------------------------------------------------------------------

class Citation(BaseModel):
    model_config = ConfigDict(extra="ignore")
    chunk_id: str
    source_type: str
    run_id: str
    section: Optional[str] = None
    snippet: str

    @field_validator("snippet")
    @classmethod
    def cap_snippet(cls, v: str) -> str:
        if len(v) > 200:
            return v[:197] + "..."
        return v


class RetrievedContext(BaseModel):
    model_config = ConfigDict(extra="ignore")
    chunk_id: str
    score: float
    retriever: str  # dense | bm25 | rrf | fact_store


class NeedsNewAnalysis(BaseModel):
    model_config = ConfigDict(extra="ignore")
    suggested_question: str
    suggested_dataset_hint: Optional[str] = None


class RunMetadata(BaseModel):
    model_config = ConfigDict(extra="ignore")
    llm_used: str = "extractive"  # groq | gemini | extractive
    embedder_id: str = "tfidf"
    latency_ms: float = 0.0
    tokens: int = 0
    retries: int = 0
    warnings: List[str] = Field(default_factory=list)


QAStatus = Literal[
    "answered",
    "not_in_context",
    "needs_new_analysis",
    "clarification_needed",
    "out_of_scope",
    "blocked",
    "error",
]


class QAAnswer(BaseModel):
    model_config = ConfigDict(extra="ignore")
    session_id: Optional[str] = None
    turn_id: int = 1
    status: QAStatus
    answer: str
    citations: List[Citation] = Field(default_factory=list)
    retrieved_context: List[RetrievedContext] = Field(default_factory=list)
    # Retrieval similarity is not a calibrated probability of answer correctness.
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    numbers_verified: bool = False
    needs_new_analysis: Optional[NeedsNewAnalysis] = None
    clarification_question: Optional[str] = None
    suggested_followups: List[str] = Field(default_factory=list)
    run_metadata: RunMetadata = Field(default_factory=RunMetadata)


class MemoryIndexInfo(BaseModel):
    model_config = ConfigDict(extra="ignore")
    run_id: str
    namespace: str
    embedder_id: str
    n_chunks: int = 0
    n_facts: int = 0
    superseded_run_versions: List[str] = Field(default_factory=list)
    content_hashes_added: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
