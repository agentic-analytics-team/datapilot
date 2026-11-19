"""Resolve calendar and business paraphrases without adding unsupported facts."""
import re
from core.query_intent import canonical


def rewrite_query(query, history):
    # Resolve an explicitly named quarter, including natural month ranges.
    for number, names in [(1, r"january\s+(?:to|through|until|[-–])\s+march"),
                          (2, r"april\s+(?:to|through|until|[-–])\s+june"),
                          (3, r"july\s+(?:to|through|until|[-–])\s+september"),
                          (4, r"october\s+(?:to|through|until|[-–])\s+december")]:
        query = re.sub(rf"\b(?:{names})\s+(20\d{{2}})\b", rf"Q{number} \1 forecast total", query, flags=re.I)
    if history and re.search(r"\b(it|its|that|those|this model|same model)\b", query, re.I) and len(query.split()) < 16:
        previous = next((t for t in reversed(history) if t.get("response", {}).get("status") == "answered"), None)
        if previous:
            model = re.search(r"best_model\s*[:=]\s*([a-zA-Z0-9_-]+)", previous.get("response", {}).get("answer", ""))
            if model:
                query = re.sub(r"\b(its|it|that|this model|same model)\b", model.group(1), query, flags=re.I)
            else:
                query = previous["question"] + " " + query
    return query
