"""Replay saved native results through Agent 5 without changing live memory or using an LLM."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from agents.agent5_memory_qa.agent import run_agent5, ask_agent5
from core.agent5_config import settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="Native Agent 3 results.json")
    parser.add_argument("--report", type=Path, help="Native Agent 4 JSON; defaults to adjacent agent4_report.json")
    parser.add_argument("--question", action="append", required=True, help="Repeat for multiple follow-up questions")
    parser.add_argument("--output", type=Path, help="Optional JSON verification record; never includes the access token")
    args = parser.parse_args()
    analytics = json.loads(args.results.read_text(encoding="utf-8"))
    report_path = args.report or args.results.with_name("agent4_report.json")
    state = {"run_id": analytics["run_metadata"]["run_id"], "analysis_results": analytics,
             "report_results": json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}}
    original_dir = settings.MEMORY_DIR
    try:
        with TemporaryDirectory(prefix="datapilot-agent5-") as temporary:
            settings.MEMORY_DIR = Path(temporary)
            indexed = run_agent5(state)
            if indexed["memory_results"]["status"] != "ready":
                raise RuntimeError(indexed["memory_results"])
            answers = [{"question": q, "response": ask_agent5(q, state["run_id"], indexed["memory_access_token"], "verification")}
                       for q in args.question]
            record = {"run_id": state["run_id"], "memory_results": indexed["memory_results"], "answers": answers,
                      "live_llm_calls": False, "live_memory_modified": False}
    finally:
        settings.MEMORY_DIR = original_dir
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status": record["memory_results"]["status"],
                      "answers": [{"question": row["question"], "status": row["response"]["status"],
                                   "sources": len(row["response"]["citations"])} for row in answers]}, indent=2))


if __name__ == "__main__":
    main()
