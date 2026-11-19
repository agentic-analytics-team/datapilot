"""Read generated report artifacts through an explicit, bounded path boundary."""
import json
from pathlib import Path
import uuid
from core.agent3_config import settings as output_settings
from models.agent5_models import SecurityError, InputContractError


def read_artifact(path):
    path = Path(path).resolve()
    root = output_settings.OUTPUT_DIR.resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise SecurityError("Artifact ingestion is restricted to generated files inside the configured output directory.")
    if path.stat().st_size > 16 * 1024 * 1024:
        raise InputContractError("The report artifact exceeds the ingestion size limit.")
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data,dict):
            raise InputContractError("A report JSON artifact must contain an object.")
        return data
    if path.suffix.lower() in {".md", ".txt"}:
        return path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        if len(reader.pages)>25:
            raise InputContractError("Report ingestion supports at most 25 PDF pages.")
        text="\n\n".join(page.extract_text() or "" for page in reader.pages)
        if len(text)>500000:
            raise InputContractError("Extracted report text exceeds the ingestion limit.")
        return text
    raise InputContractError("Use JSON, Markdown, text or PDF report artifacts.")


def ingest_artifacts(*, results_path=None, report_path=None, run_id=None, access_token=None):
    """Native Agent 5 entry point for existing generated artifacts, never raw code."""
    from agents.agent5_memory_qa.agent import run_agent5
    if not results_path and not report_path:
        raise InputContractError("Supply analytical results or a report artifact.")
    analytics = read_artifact(results_path) if results_path else {"status":"completed"}
    if not isinstance(analytics,dict):
        raise InputContractError("Analytical results must be JSON.")
    report = read_artifact(report_path) if report_path else {}
    state={"run_id":run_id or (analytics.get("run_metadata") or {}).get("run_id") or uuid.uuid4().hex,
           "analysis_results":analytics,"report_results":report if isinstance(report,dict) else {"status":"completed","markdown_report":report},
           "_artifact_report_only":not bool(results_path)}
    if access_token:state["memory_access_token"]=access_token
    return run_agent5(state)
