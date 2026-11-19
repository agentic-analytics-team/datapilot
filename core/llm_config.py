"""
Shared Groq configuration for all DataPilot agents.

Agent 1, Agent 2, Agent 4, and optional Agent 3 narration use this configuration.
Set GROQ_API_KEY and GROQ_MODEL in the project's .env file.
"""

import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import SecretStr


def get_groq_llm(temperature: float = 0) -> ChatGroq:
    """Create a ChatGroq model using the central DataPilot configuration."""
    load_dotenv()

    api_key = os.getenv("GROQ_API_KEY")
    model_name = os.getenv("GROQ_MODEL")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Add it to the project's .env file."
        )

    if not model_name:
        raise ValueError(
            "GROQ_MODEL is missing. Add a currently supported Groq model ID "
            "to the project's .env file."
        )

    return ChatGroq(
        api_key=SecretStr(api_key),
        model=model_name,
        temperature=temperature,
        timeout=float(os.getenv("DATAPILOT_LLM_TIMEOUT", "20")),
        max_retries=0,
    )
