"""Generate Agent 4's report from a saved native Agent 3 results file."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agents.agent4_report_insight.agent4 import run_agent4


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', required=True, help='Path to Agent 3 results.json')
    parser.add_argument('--question', default='', help='Business objective; defaults to the saved analysis plan')
    parser.add_argument('--offline', action='store_true', help='Use the computed-evidence summary without LLM calls')
    args=parser.parse_args()
    if args.offline:
        os.environ['AGENT4_USE_LLM']='false'
    raw=json.loads(Path(args.results).read_text(encoding='utf-8'))
    state={'analysis_results':raw,'business_question':args.question}
    result=run_agent4(state)
    report=result['report_results']
    print('Agent 4 status:',report['status'])
    for name,path in report.get('artifacts',{}).items():
        print(name+':',path)
    if report.get('error_message'):
        print(report['error_message'])
    return 1 if report['status'] in {'error','skipped'} else 0


if __name__=='__main__':
    raise SystemExit(main())
