"""Audit saved outputs and calculate presentation metrics without rerunning models."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics

import pandas as pd


def percent(n, d):
    return 100*n/d if d else None


def summarize(folder: Path):
    manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    runs=[]
    rows=[]
    for case in manifest['cases']:
        file=folder/'runs'/f"{case['case_id']}.json"
        if not file.exists():
            raise ValueError(f"Run is still missing: {case['case_id']}")
        run=json.loads(file.read_text(encoding='utf-8'))
        statefile=folder/'states'/file.name
        state=json.loads(statefile.read_text(encoding='utf-8')) if statefile.exists() else {}
        actions=[r.get('action','') for r in (state.get('report_results') or {}).get('recommendations',[])]
        record={'case_id':case['case_id'], 'business_question':case['business_question'],
                'seconds':run.get('workflow_seconds'), 'analytics_status':run.get('analytics_status'),
                'report_status':run.get('report_status'), 'report_mode':run.get('report_generation_mode'),
                'memory_status':run.get('memory_status'), 'errors':run.get('errors',[]),
                'exception':run.get('exception'), 'llm_calls':len(run.get('provider_calls',[])),
                'total_tokens':run.get('total_tokens',0)}
        runs.append(record)
        for q in run.get('qa',[]):
            item=dict(q)
            item['case_id']=case['case_id']
            item['initial_system_pass']=q['system_pass']
            item['initial_baseline_pass']=q['baseline_pass']
            # The frozen criterion is "a recommendation in the saved report".
            # Accept ANY supported recommendation, not only the first list item.
            if q['kind']=='recommendation':
                for prefix, response in [('system',q['response']),('baseline',q['baseline_response'])]:
                    supported=any(a and a in response.get('answer','') for a in actions)
                    cited=any(c.get('chunk_id') in q['gold_relevant_chunk_ids'] for c in response.get('citations',[]))
                    item[prefix+'_pass']=response.get('status')=='answered' and supported and cited
            item['system_status']=q['response'].get('status')
            item['baseline_status']=q['baseline_response'].get('status')
            rows.append(item)
    positives=[r for r in rows if r['kind'] in {'answerable','recommendation'}]
    available=[r for r in positives if r['gold_evidence_available']]
    unsupported=[r for r in rows if r['kind'] in {'needs_new_analysis','blocked'}]
    routing=[r for r in rows if r['system_status']=='needs_new_analysis']
    baseline_routing=[r for r in rows if r['baseline_status']=='needs_new_analysis']
    metrics={
        'planned_workflow_runs':len(manifest['cases']), 'completed_workflow_records':len(runs),
        'fully_completed_analytics':sum(r['analytics_status']=='completed' for r in runs),
        'partial_analytics':sum(r['analytics_status']=='partial' for r in runs),
        'ready_memories':sum(r['memory_status']=='ready' for r in runs),
        'planned_qa_checks':sum(len(c['qa_cases']) for c in manifest['cases']),
        'executed_qa_checks':len(rows), 'distinct_followup_wordings':len({r['question'] for r in rows}),
        'positive_checks':len(positives), 'positive_checks_with_gold_evidence_available':len(available),
        'unsupported_checks':len(unsupported),
        'system_gold_passes':sum(r['system_pass'] for r in rows),
        'baseline_gold_passes':sum(r['baseline_pass'] for r in rows),
        'system_gold_pass_pct':percent(sum(r['system_pass'] for r in rows),len(rows)),
        'baseline_gold_pass_pct':percent(sum(r['baseline_pass'] for r in rows),len(rows)),
        'system_positive_answer_pass_pct':percent(sum(r['system_pass'] for r in positives),len(positives)),
        'baseline_positive_answer_pass_pct':percent(sum(r['baseline_pass'] for r in positives),len(positives)),
        'system_available_positive_answer_pass_pct':percent(sum(r['system_pass'] for r in available),len(available)),
        'baseline_available_positive_answer_pass_pct':percent(sum(r['baseline_pass'] for r in available),len(available)),
        'retrieval_hit_at_1_count':sum(r['retrieval_hit_at_1'] for r in positives),
        'retrieval_hit_at_6_count':sum(r['retrieval_hit_at_6'] for r in positives),
        'end_to_end_evidence_hit_at_6_pct':percent(sum(r['retrieval_hit_at_6'] for r in positives),len(positives)),
        'retrieval_recall_at_6_given_evidence_available_pct':percent(sum(r['retrieval_hit_at_6'] for r in available),len(available)),
        'baseline_retrieval_hit_at_1_pct':percent(sum(r['retrieval_hit_at_1'] for r in positives),len(positives)),
        'system_safe_routing_correct':sum(r['system_pass'] for r in unsupported),
        'system_safe_routing_pct':percent(sum(r['system_pass'] for r in unsupported),len(unsupported)),
        'baseline_safe_routing_pct':percent(sum(r['baseline_pass'] for r in unsupported),len(unsupported)),
        'new_analysis_routes':len(routing),
        'new_analysis_true_routes':sum(r['kind']=='needs_new_analysis' for r in routing),
        'new_analysis_precision_pct':percent(sum(r['kind']=='needs_new_analysis' for r in routing),len(routing)),
        'baseline_new_analysis_precision_pct':percent(sum(r['kind']=='needs_new_analysis' for r in baseline_routing),len(baseline_routing)),
        'mean_qa_seconds':statistics.mean(r['qa_seconds'] for r in rows) if rows else None,
        'p95_qa_seconds':float(pd.Series([r['qa_seconds'] for r in rows]).quantile(.95)) if rows else None,
        'mean_baseline_qa_seconds':statistics.mean(r['baseline_seconds'] for r in rows) if rows else None,
        'mean_workflow_seconds':statistics.mean(r['seconds'] for r in runs if r['seconds'] is not None),
        'mean_fully_completed_workflow_seconds':statistics.mean(r['seconds'] for r in runs if r['analytics_status']=='completed' and r['seconds'] is not None),
        'min_workflow_seconds':min(r['seconds'] for r in runs if r['seconds'] is not None),
        'max_workflow_seconds':max(r['seconds'] for r in runs if r['seconds'] is not None),
        'total_provider_calls':sum(r['llm_calls'] for r in runs),
        'total_provider_tokens':sum(r['total_tokens'] for r in runs),
        'mean_provider_tokens_per_workflow':statistics.mean(r['total_tokens'] for r in runs),
        'qa_additional_llm_tokens':sum(r['new_llm_tokens_for_qa'] for r in rows),
        'valid_report_fallbacks':sum(r['report_mode']=='deterministic' for r in runs),
        'recommendation_audit_changes':sum(r['system_pass']!=r['initial_system_pass'] or r['baseline_pass']!=r['initial_baseline_pass'] for r in rows),
    }
    metrics['gold_pass_improvement_percentage_points']=metrics['system_gold_pass_pct']-metrics['baseline_gold_pass_pct']
    validation=json.loads((folder/'input_validation.json').read_text(encoding='utf-8'))
    metrics['input_validation_passes']=sum(v['passed'] for v in validation)
    metrics['input_validation_checks']=len(validation)
    details={'manifest':manifest,'metrics':metrics,'runs':runs,'input_validation':validation,'qa_results':rows,
             'scoring_audit':'Recommendation questions accept any actual recommendation cited from the saved report. The initial worker incorrectly required the first recommendation only; all cases were audited using the same corrected criterion. No application logic was modified.',
             'limitations':['One supplied sales dataset, 500 rows and 17 columns.',
                            '36 checks comprise 16 distinct wordings reused across six contexts; they are not 36 independent question wordings.',
                            'No independent held-out dataset or blind gold annotation.',
                            'Forecast QA checks stored estimates, not real future outcomes.',
                            'Baseline is a controlled Q&A ablation using the same upstream results; no second full pipeline was run for it.',
                            'Metrics use checks of numeric values, citation subjects and routing, not a complete human evaluation of narrative quality.',
                            'Unavailable gold evidence from failed upstream steps counts as an end-to-end miss; conditional retrieval recall is also reported.',
                            'Live network/service latency includes retries. Each model call used a 75-second request timeout.',
                            'No currency cost is claimed; provider token counts are measured.']}
    (folder/'summary.json').write_text(json.dumps(details,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    pd.DataFrame(runs).drop(columns=['errors']).to_csv(folder/'workflow_runs.csv',index=False)
    flat=[]
    for r in rows:
        flat.append({k:r[k] for k in ['case_id','id','question','kind','gold_value','gold_evidence_available',
                                    'retrieval_hit_at_1','retrieval_hit_at_6','baseline_pass','system_pass',
                                    'baseline_status','system_status','baseline_seconds','qa_seconds']})
    pd.DataFrame(flat).to_csv(folder/'qa_checks.csv',index=False)
    chart=[{'Metric':'Gold checks passed (%)','Baseline':metrics['baseline_gold_pass_pct'],'DataPilot':metrics['system_gold_pass_pct']},
           {'Metric':'Requested answers correct (%)','Baseline':metrics['baseline_positive_answer_pass_pct'],'DataPilot':metrics['system_positive_answer_pass_pct']},
           {'Metric':'Correct unsupported-request routing (%)','Baseline':metrics['baseline_safe_routing_pct'],'DataPilot':metrics['system_safe_routing_pct']}]
    pd.DataFrame(chart).to_csv(folder/'slide_chart_data.csv',index=False)
    print(json.dumps(metrics,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    summarize(parser.parse_args().folder.resolve())
