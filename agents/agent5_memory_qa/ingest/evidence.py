"""Index native analytical evidence and report sections, never the raw dataset."""
from datetime import datetime, timezone
import hashlib
import json
import math
import re
from typing import Any

from core.agent5_config import settings
from models.agent5_models import Chunk, ChunkMetadata, FactItem, InputContractError
from agents.agent5_memory_qa.ingest.chunker import MarkdownChunker
from agents.agent5_memory_qa.ingest.sanitize import sanitize_dict_strings, sanitize_text
from agents.agent5_memory_qa.security.injection import is_chunk_poisoned


def prepare_evidence(state: dict[str, Any], run_id: str):
    analytics = sanitize_dict_strings(state.get("analysis_results") or {})
    report = sanitize_dict_strings(state.get("report_results") or {})
    chunks: list[Chunk] = []
    facts: list[FactItem] = []
    warnings = list(dict.fromkeys(str(w) for w in (analytics.get("warnings") or []) + (analytics.get("errors") or [])))
    seen: set[tuple[str, str]] = set()
    now = datetime.now(timezone.utc).isoformat()
    chunker = MarkdownChunker(target_tokens=220, max_tokens=350)

    def add(section: str, text: str, source: str = "analytics"):
        text, section = sanitize_text(text).strip(), sanitize_text(section)
        if not text or (section, text) in seen:
            return
        if is_chunk_poisoned(text)[0] or is_chunk_poisoned(section)[0]:
            warnings.append("Instruction-like source content was excluded from memory.")
            return
        if len(chunks) >= settings.MAX_CHUNKS:
            warnings.append("Memory evidence limit reached; some source content was not indexed.")
            return
        seen.add((section, text))
        digest = hashlib.sha256(f"{source}|{section}|{text}".encode()).hexdigest()
        cid = f"{run_id}-{digest[:20]}"
        chunks.append(Chunk(chunk_id=cid, text=text, metadata=ChunkMetadata(
            chunk_id=cid, run_id=run_id, source_type=source, section_path=section,
            has_numbers=bool(re.search(r"\d", text)), content_hash=digest, created_at=now)))

    def readable(value: Any) -> str:
        if isinstance(value, float):
            if not math.isfinite(value):
                return "unavailable"
            return format(value, ".12g")
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False, allow_nan=False)
        return str(value)

    excluded = {"artifact_path", "path", "json_path", "markdown_path", "analysis_plan", "library_versions"}

    def walk(value: Any, section: str, depth: int = 0):
        if depth > 12 or len(chunks) >= settings.MAX_CHUNKS:
            warnings.append("Memory evidence limit reached; some source content was not indexed.")
            return
        if isinstance(value, dict):
            scalars = {k: v for k, v in value.items() if k not in excluded and not isinstance(v, (dict, list)) and v is not None}
            text = "; ".join(f"{k}: {readable(v)}" for k, v in scalars.items())
            if text:
                add(section, f"{section}: {text}")
            for k, v in scalars.items():
                if isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v):
                    # Numeric facts retain the entire row context, including group labels.
                    kind, split = "analytics", "observed"
                    if section.startswith("Future forecast"):
                        kind, split = "future_forecast", "forecast"
                    elif section.startswith("Model "):
                        kind = "model_metric"
                        split = "test" if ".test_metrics" in section else "cv" if ".cv_scores" in section else "analysis"
                    facts.append(FactItem(key=f"{kind}|{section}|{k}|{split}", kind=kind, subject=section,
                                          metric=str(k), split=split, value=float(v), text=f"{section}: {text}", source_path=f"{section}.{k}"))
            for k, v in value.items():
                if k not in excluded and isinstance(v, (dict, list)):
                    walk(v, f"{section}.{k}", depth + 1)
        elif isinstance(value, list):
            limit = min(len(value), 500)
            if limit < len(value):
                warnings.append(f"Only the first {limit} entries of {section} were indexed.")
            for i, item in enumerate(value[:limit]):
                if isinstance(item, (dict, list)):
                    walk(item, f"{section}[{i}]", depth + 1)
                elif item is not None:
                    add(section, f"{section}: {readable(item)}")
        elif value is not None:
            add(section, f"{section}: {readable(value)}")

    # Authoritative analytical results come first. Failed step data is never indexed.
    walk(analytics.get("model_comparison") or {}, "Model comparison")
    for model in analytics.get("models") or []:
        name = str(model.get("name", "model"))
        walk({k: model[k] for k in ("test_metrics", "cv_scores", "feature_importance") if k in model}, f"Model {name}")
    walk(analytics.get("statistical_results") or [], "Statistical tests")
    walk(analytics.get("eda") or {}, "Descriptive statistics EDA")
    for step in analytics.get("step_results") or []:
        if (step.get("status") == "completed" and not str(step.get("step_id", "")).startswith("P")
                and step.get("action") not in {"correct_dtypes", "handle_missing_values", "generate_visualization"}):
            walk(step.get("data"), f"Step {step.get('step_id')}: {step.get('name') or step.get('action')}")
    future = analytics.get("future_forecast") or {}
    if future.get("status") == "completed":
        walk({k: future[k] for k in ("model", "target_column", "frequency", "forecast_start", "forecast_end", "training_end", "period_count", "total_prediction") if k in future}, "Future forecast estimate total")
        walk(future.get("monthly_totals") or [], "Future forecast monthly estimates")
        walk(future.get("records") or [], "Future forecast daily estimates")
        for note in future.get("notes") or []:
            warnings.append(str(note))
        warnings.append("Forecasts are model estimates, not observed sales or guaranteed outcomes.")
    evidence_count = len(chunks)
    if not evidence_count and not state.get("_artifact_report_only"):
        raise InputContractError("Agent 5 needs completed analytical evidence from Agent 3.")

    understanding = sanitize_dict_strings(state.get("question_analysis") or {})
    summary = sanitize_dict_strings((state.get("dataset_profile") or {}).get("summary") or {})
    for label, value in [("Business objective", understanding.get("business_objective")),
                         ("Target variable", understanding.get("target_variable")),
                         ("Problem type", understanding.get("problem_type")),
                         ("Dataset overview", summary)]:
        if value:
            add(label, f"{label}: {readable(value)}", "business_context")

    # Report recommendations remain explicitly attributed rather than promoted to facts.
    if report.get("status") in {"completed", "partial"}:
        if state.get("_artifact_report_only"):
            for section, content in chunker.split_markdown_into_sections(report.get("markdown_report") or ""):
                source_section = "Report recommendations" if "recommend" in section.lower() else "Report " + section
                for part in chunker.chunk_section(section,content):
                    add(source_section,part,"report")
            warnings.append("Report-only memory: underlying computed results were not supplied. Numeric analysis requests require the results artifact.")
        add("Executive summary", str(report.get("executive_summary") or ""), "report")
        for key in ("key_findings", "business_insights", "recommendations"):
            for i, item in enumerate(report.get(key) or []):
                section = f"Report {key.replace('_', ' ')} {i + 1}"
                text = "; ".join(f"{k}: {readable(v)}" for k, v in item.items() if k not in {"evidence_ids", "related_findings"})
                for part in chunker.chunk_section(section, text):
                    add(section, f"{section}: {part}", "report")
        warnings.extend(report.get("limitations_and_caveats") or [])
    for warning in list(dict.fromkeys(warnings)):
        add("Limitations and warnings", str(warning), "limitation")
    if analytics.get("status") == "partial":
        warnings.append("This analysis is partial; answers cover completed steps only.")
        add("Limitations and warnings", warnings[-1], "limitation")
    # Only sanitized, non-poisoned facts whose context survived admission are persisted.
    if not chunks:
        raise InputContractError("No admissible evidence was found in the supplied artifacts.")
    texts = {c.text for c in chunks}
    facts = list({f.key: f for f in facts if f.text in texts}.values())
    return chunks, facts, list(dict.fromkeys(sanitize_text(w) for w in warnings))
