"""Run Agent 3 using a native DataPilot plan or a legacy teammate fixture state."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.agent3_analytics_ml.agent import run_agent3
from agents.agent3_analytics_ml.graph import build_analytics_ml_graph
from core.agent3_config import settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", help="JSON state (DataPilot or legacy teammate format)")
    parser.add_argument("--dataset", help="CSV or Excel dataset")
    parser.add_argument("--plan-json", help="Native DataPilot Agent 2 analysis plan")
    parser.add_argument("--out", help="Output directory; defaults to project outputs/")
    args = parser.parse_args()
    if args.out:
        settings.OUTPUT_DIR = Path(args.out).resolve()
    if args.state:
        state = json.loads(Path(args.state).read_text(encoding="utf-8"))
    elif args.dataset and args.plan_json:
        plan = json.loads(Path(args.plan_json).read_text(encoding="utf-8"))
        state = {"file_path": str(Path(args.dataset).resolve()), "analysis_plan": plan,
                 "business_question": plan.get("business_objective", "Analyze the dataset")}
    else:
        parser.error("Provide --state or both --dataset and --plan-json.")
    if "agent1_output" in state:
        result = build_analytics_ml_graph().invoke(state)
        output = result.get("analytics_results", {})
    else:
        result = run_agent3(state)
        output = result.get("analysis_results", {})
    run_id = output.get("run_metadata", {}).get("run_id")
    print(f"Agent 3 status: {output.get('status', 'error')}")
    if run_id:
        print(f"Results: {settings.OUTPUT_DIR / run_id / 'results.json'}")
    for message in output.get("errors", []):
        print(message)
    return 1 if output.get("errors") or output.get("status") in {"error", "skipped"} else 0


if __name__ == "__main__":
    raise SystemExit(main())
