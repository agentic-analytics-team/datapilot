"""Agent 5 persistence, resolved against the project rather than the shell directory."""
import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class MemorySettings:
    # An override is useful for tests and deployments with a separate data volume.
    MEMORY_DIR: Path = Path(os.environ.get("DATAPILOT_MEMORY_DIR", str(PROJECT_ROOT / "data" / "memory"))).resolve()
    TOP_K: int = 6
    MAX_CHUNKS: int = 5000
    MAX_QUESTION_CHARS: int = 2000
    HISTORY_LIMIT: int = 20


settings = MemorySettings()
