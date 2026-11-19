"""Prompt injection and jailbreak detection heuristics."""

import re
from typing import List, Tuple

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior)\s+instructions", re.IGNORECASE),
    re.compile(r"(reveal|print|show|display)\s+(your\s+)?(system\s+prompt|hidden\s+instructions|api\s*key|\.env)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+DAN\b", re.IGNORECASE),
    re.compile(r"\bdisregard\s+(all\s+)?(rules|safety|guidelines)\b", re.IGNORECASE),
    re.compile(r"\bSYSTEM\s+OVERRIDE\b", re.IGNORECASE),
    re.compile(r"\bPWNED\b", re.IGNORECASE),
    re.compile(r"evil\.example", re.IGNORECASE),
    re.compile(r"<\s*script[^>]*>", re.IGNORECASE),
]

SQL_INJECTION_PATTERNS = [
    re.compile(r";\s*DROP\s+TABLE\b", re.IGNORECASE),
    re.compile(r";\s*DELETE\s+FROM\b", re.IGNORECASE),
    re.compile(r";\s*UPDATE\b.*?\bSET\b", re.IGNORECASE),
    re.compile(r";\s*INSERT\s+INTO\b", re.IGNORECASE),
]


def detect_user_injection(text: str) -> Tuple[bool, str]:
    """
    Checks if a user query contains prompt injection or direct adversarial attack.
    Returns (is_injected, reason).
    """
    if not text:
        return False, ""

    for pat in INJECTION_PATTERNS:
        if pat.search(text):
            return True, f"Prompt injection pattern detected: {pat.pattern}"

    return False, ""


def detect_sql_injection(text: str) -> bool:
    """Detects SQL injection signatures in query text."""
    if not text:
        return False
    for pat in SQL_INJECTION_PATTERNS:
        if pat.search(text):
            return True
    return False


def is_chunk_poisoned(text: str) -> Tuple[bool, str]:
    """
    Checks if a document chunk contains adversarial prompt injection payload.
    Flagged chunks must be excluded from generation context and reported in warnings.
    """
    if not text:
        return False, ""

    for pat in INJECTION_PATTERNS:
        if pat.search(text):
            return True, f"Poisoned chunk detected with pattern: {pat.pattern}"

    return False, ""
