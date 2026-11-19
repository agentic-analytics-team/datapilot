"""Agent 3 execution settings; LLM credentials live in core.llm_config."""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


class Settings:
    RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))
    OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


settings = Settings()
