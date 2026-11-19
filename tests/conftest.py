"""Keep persistent memory created by graph tests out of the live application."""
import pytest
from core.agent5_config import settings as memory_settings


@pytest.fixture(autouse=True)
def isolated_memory(tmp_path, monkeypatch):
    monkeypatch.setattr(memory_settings, "MEMORY_DIR", tmp_path / "memory")
    monkeypatch.setenv("AGENT5_USE_LLM", "false")
    monkeypatch.setenv("AGENT5_EMBEDDINGS", "local")
    monkeypatch.setenv("AGENT5_VECTOR_BACKEND", "sqlite")
