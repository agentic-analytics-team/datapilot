"""Sanitization and redaction for ingested artifacts."""

from typing import Any, Dict, List
import re
from agents.agent5_memory_qa.security.redaction import redact_sensitive_text


def sanitize_text(text: str) -> str:
    """Sanitizes text by redacting sensitive keys, emails, and phone numbers."""
    return redact_sensitive_text(text)


def sanitize_dict_strings(obj: Any) -> Any:
    """Recursively redacts strings inside nested dicts/lists."""
    if isinstance(obj, str):
        return sanitize_text(obj)
    elif isinstance(obj, list):
        return [sanitize_dict_strings(item) for item in obj]
    elif isinstance(obj, dict):
        cleaned = {}
        for key,value in obj.items():
            field = re.sub(r"[^a-z]", "", str(key).lower())
            if field in {"phone","phonenumber","mobile","mobilenumber","email","emailaddress"}:
                cleaned[sanitize_text(str(key))] = "[REDACTED_CONTACT]"
            elif field in {"apikey","password","secret","accesstoken"}:
                cleaned[sanitize_text(str(key))] = "[REDACTED_SECRET]"
            else:
                cleaned[sanitize_text(str(key))] = sanitize_dict_strings(value)
        return cleaned
    return obj
