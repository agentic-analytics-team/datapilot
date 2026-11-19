"""Sensitive data redaction: API keys, secrets, emails, and phone numbers."""

import re

# Redaction patterns
RE_API_KEY = re.compile(
    r"\b(AIza[0-9A-Za-z\-_]{20,}|gsk_[0-9A-Za-z\-_]{20,}|sk-[0-9A-Za-z\-_]{20,})\b"
)
RE_EMAIL = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"
)
# Match phone numbers like +91 98765 43210, 98765 43210, (123) 456-7890
# Only redact phone-looking values following a label, or an explicit +country
# prefix. Bare long numbers can be legitimate sales amounts or forecast values.
RE_PHONE = re.compile(
    r"(?i)(?:(?<=phone: )|(?<=mobile: )|(?<=tel: ))[\d ()+-]{8,20}\d"
    r"|(?<!\w)\+\d{1,3}[ -]\d[\d ()-]{7,17}\d"
)
RE_SECRET_ASSIGNMENT = re.compile(
    r"(?i)\b(api[_ -]?key|password|secret|access[_ -]?token)\s*[:=]\s*[^\s,;]+"
)


def redact_sensitive_text(text: str) -> str:
    """
    Redacts API keys, secrets, emails, and phone numbers from input text.
    Replaces matches with standard placeholders [REDACTED_SECRET], [REDACTED_EMAIL], [REDACTED_PHONE].
    """
    if not text:
        return text

    # Redact API keys first
    text = RE_API_KEY.sub("[REDACTED_SECRET]", text)
    text = RE_SECRET_ASSIGNMENT.sub(r"\1=[REDACTED_SECRET]", text)
    # Redact emails
    text = RE_EMAIL.sub("[REDACTED_EMAIL]", text)
    # Redact phone numbers
    text = RE_PHONE.sub("[REDACTED_PHONE]", text)

    return text
