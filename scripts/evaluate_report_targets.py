"""Reproducible 50-case functional evaluation against the report's nine targets.

This is a new, explicitly defined evaluation, not the report's unavailable gold set.
Never imports expected values into application logic or substitutes normal outputs.
"""
from __future__ import annotations
import argparse
from contextlib import redirect_stdout, redirect_stderr
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False,default=str),encoding='utf-8')


def prepare(folder):
    if (folder/'manifest.json').exists(): raise ValueError('Use a new directory to preserve the frozen evaluation.')
    data=folder/'datasets'; data.mkdir(parents=True,exist_ok=True)
    sales=ROOT/'uploads/edf1785ce25f4204914c6c7d53708768.csv'
    rng=np.random.default_rng(84179)
    n=300
    finance=pd.DataFrame({'Revenue':rng.uniform(100,1000,n),'Expense':rng.uniform(50,500,n),
                          'Department':np.tile(['Accounts','Sales','Support'],100),'Date':pd.date_range('2024-01-01',periods=n)})
    finance['Profit']=finance.Revenue-finance.Expense
    ops=pd.DataFrame({'CpuLoad':rng.uniform(5,95,n),'Site':np.tile(['London','Berlin','Tokyo'],100)})
    ops['ResponseMs']=30+ops.CpuLoad*2+rng.normal(0,10,n)
    factory=pd.DataFrame({'Temperature':rng.normal(70,5,n),'Pressure':rng.normal(20,2,n),'Machine':np.tile(['Alpha','Beta','Gamma'],100)})
    factory['RejectRate']=.03+.001*(factory.Temperature-70)+.002*(factory.Pressure-20)+rng.normal(0,.002,n)
    frames={'sales':pd.read_csv(sales),'finance':finance,'operations':ops,'manufacturing':factory}
    paths={'sales':sales}
    for name,frame in list(frames.items()):
        if name!='sales':
            paths[name]=data/f'{name}.csv'; frame.to_csv(paths[name],index=False)
    olist=ROOT/'uploads/c07c0c14b2bf4d4e841f517118e87655.csv'
    if not olist.exists(): raise FileNotFoundError('The supplied Olist orders CSV is needed for the two real Olist cases.')
    frames['olist']=pd.read_csv(olist); paths['olist']=olist
    cases=[]
    def add(dataset,question,operation,gold,followup,target=None,problem='descriptive'):
        cases.append({'id':f'case_{len(cases)+1:02d}','dataset':dataset,'path':str(paths[dataset].resolve()),'question':question,
                      'operation':operation,'gold':gold,'followup':followup,'target':target,'problem_type':problem,'expected_status':'completed'})
    def stat(dataset,column,fn):
        value=float(getattr(frames[dataset][column],fn)())
        word={'min':'minimum','max':'maximum'}.get(fn,fn)
        add(dataset,f'Calculate {word} {column}.','descriptive_statistics',{'kind':'stat','column':column,'statistic':fn,'value':value},f'What is {word} {column}?')
    def group(dataset,column,key,fn):
        values={str(k):float(v) for k,v in frames[dataset].groupby(key)[column].agg(fn).items()}
        selected=next(iter(values))
        add(dataset,f'Calculate {fn} {column} by {key}.','group_aggregation',{'kind':'group','column':column,'group':key,'values':values,'value':values[selected]},f'What is {fn} {column} for {selected}?')
    def corr(dataset,a,b):
        value=float(frames[dataset][a].corr(frames[dataset][b]))
        add(dataset,f'Calculate Pearson correlation between {a} and {b}.','correlation_analysis',{'kind':'correlation','a':a,'b':b,'value':value},f'What is the correlation between {a} and {b}?',problem='diagnostic')
    stat('sales','Quantity','mean');stat('sales','Unit_Price_INR','median');stat('sales','Profit_INR','mean');stat('sales','Revenue_INR','sum')
    group('sales','Revenue_INR','Region','sum');group('sales','Profit_INR','Sales_Channel','mean')
    corr('sales','Discount_Percent','Quantity');corr('sales','Discount_Percent','Profit_INR')
    add('sales','Predict Revenue_INR sales for Q1 2026 using Order_Date.','train_forecasting_model',{'kind':'forecast','start':'2026-01-01','end':'2026-03-31','periods':90},'What is the total forecast for Q1 2026?',target='Revenue_INR',problem='time_series_forecasting')
    group('sales','Quantity','Product','sum')
    for wording in ['Show the order_status distribution.','Count the frequency of order_status.']:
        counts={str(k):int(v) for k,v in frames['olist'].order_status.value_counts().items()}
        add('olist',wording,'distribution_analysis',{'kind':'frequency','column':'order_status','values':counts,'value':counts['delivered']},'What is count for delivered?')
    for col,fn in [('Profit','mean'),('Expense','median'),('Profit','min'),('Revenue','max')]:stat('finance',col,fn)
    group('finance','Revenue','Department','sum');group('finance','Profit','Department','mean');corr('finance','Expense','Profit')
    monthly=finance.set_index('Date').Revenue.resample('MS').sum()
    add('finance','Calculate monthly Revenue trend using Date.','trend_analysis',{'kind':'trend','value':float(monthly.iloc[0])},'What is Revenue for 2024-01?')
    for col,fn in [('ResponseMs','mean'),('CpuLoad','median'),('ResponseMs','min'),('ResponseMs','max')]:stat('operations',col,fn)
    group('operations','ResponseMs','Site','mean');corr('operations','CpuLoad','ResponseMs')
    for col,fn in [('Temperature','mean'),('Pressure','median'),('RejectRate','mean')]:stat('manufacturing',col,fn)
    group('manufacturing','RejectRate','Machine','mean');corr('manufacturing','Temperature','RejectRate');corr('manufacturing','Pressure','RejectRate')
    for seed in range(4):
        gen=np.random.default_rng(9751+seed); m=240
        customer=pd.DataFrame({'Tenure':gen.uniform(1,72,m),'MonthlySpend':gen.uniform(10,100,m),'SupportCalls':gen.integers(0,8,m)})
        customer['Churn']=np.where(customer.Tenure-6*customer.SupportCalls+gen.normal(0,6,m)<15,'Yes','No')
        name=f'customers_{seed}'; paths[name]=data/f'{name}.csv';customer.to_csv(paths[name],index=False);frames[name]=customer
        add(name,'Classify Churn using Tenure, MonthlySpend and SupportCalls.','train_classifier',{'kind':'model','metric':'accuracy'},'Which model is best?',target='Churn',problem='predictive_classification')
    for seed in range(4):
        gen=np.random.default_rng(4271+seed); m=240
        frame=pd.DataFrame({'Feature_A':gen.normal(size=m),'Feature_B':gen.normal(size=m)})
        frame['Revenue']=20+3*frame.Feature_A+(4*frame.Feature_B**2 if seed%2 else 2*frame.Feature_B)+gen.normal(0,.3,m)
        name=f'regression_{seed}'; paths[name]=data/f'{name}.csv';frame.to_csv(paths[name],index=False);frames[name]=frame
        add(name,'Predict Revenue from Feature_A and Feature_B.','train_regressor',{'kind':'model','metric':'rmse'},'Which model is best?',target='Revenue',problem='predictive_regression')
    assert len(cases)==40
    for fault in ['empty_question','missing_file','empty_dataset','unknown_column','vague_question','constant_correlation',
                  'one_class','invalid_plan_operation','missing_plan_column','upstream_exception']:
        cases.append({'id':f'case_{len(cases)+1:02d}','fault':fault,'expected_status':'handled'})
    manifest={'date':'2026-11-19','cases':cases,'counts':{'positive':40,'fault_injection':10},
        'targets':{'business_understanding_accuracy':90,'analysis_plan_validity':92,'analytical_result_accuracy':86,
                   'ml_model_selection_accuracy':88,'final_answer_accuracy':85,'retrieval_recall':88,'failure_detection_recall':85,
                   'end_to_end_task_success':82,'mean_latency_seconds':75},
        'datasets':{name:{'path':str(path.resolve()),'rows':len(frames[name]),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                          'source':'supplied_real_csv' if name in {'sales','olist'} else 'explicitly_synthetic'} for name,path in paths.items()},
        'scope':'New functional benchmark with explicit gold calculations and fault injections. Not the report original unavailable 50-case test set.'}
    write(folder/'manifest.json',manifest)
    print('Frozen 50 cases: 40 normal workflows and 10 fault injections.')


def numeric_match(text,value):
    text=__import__('re').sub(r'\[[^\]]*\]','',text)
    values=__import__('re').findall(r'(?<![A-Za-z0-9])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?',text)
    return any(abs(float(v)-value)<=max(1e-6,abs(value)*1e-5) for v in values)


def analytical_check(state,gold,operation):
    records=[s for s in state['analysis_results'].get('step_results',[]) if s.get('action')==operation and s.get('status')=='completed']
    if not records:return False
    data=records[0].get('data') or {}; kind=gold['kind']
    close=lambda a,b: math.isclose(float(a),float(b),rel_tol=1e-7,abs_tol=1e-7)
    if kind=='stat':return any(r.get('statistic')==gold['statistic'] and close(r[gold['column']],gold['value']) for r in data.get('records',[]))
    if kind=='group':
        got={str(r[gold['group']]):r.get(gold['column'],r.get(gold['column']+'_'+next(iter((state['analysis_plan']['analysis_steps'][0]['parameters']['aggregations']).values())))) for r in data.get('records',[])}
        return set(got)==set(gold['values']) and all(close(got[k],v) for k,v in gold['values'].items())
    if kind=='correlation':return any({r['column_1'],r['column_2']}=={gold['a'],gold['b']} and close(r['coefficient'],gold['value']) for r in data.get('pairs',[]))
    if kind=='frequency':
        got={str(r[gold['column']]):r['count'] for r in data.get(gold['column'],{}).get('records',[])}
        return got==gold['values']
    if kind=='trend':return any(numeric_match(str(r),gold['value']) for r in data.get('records',[]))
    if kind=='forecast':
        f=state['analysis_results'].get('future_forecast') or {}
        return f.get('status')=='completed' and f.get('forecast_start')==gold['start'] and f.get('forecast_end')==gold['end'] and f.get('period_count')==gold['periods'] and len(f.get('records',[]))==gold['periods']
    return bool(state['analysis_results'].get('models'))


def model_check(state,frame,target,kind):
    import joblib
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score,mean_squared_error
    _,test=train_test_split(frame,test_size=.2,random_state=42,stratify=frame[target] if kind=='predictive_classification' else None)
    scores={}; metric='accuracy' if kind=='predictive_classification' else 'rmse'
    for record in state['analysis_results']['models']:
        # Only artifacts freshly produced by this benchmark are deserialized.
        estimator=joblib.load(record['artifact_path'])
        features=list(estimator.feature_names_in_) if hasattr(estimator,'feature_names_in_') else [c for c in test if c!=target]
        prediction=estimator.predict(test[features])
        score=accuracy_score(test[target],prediction) if metric=='accuracy' else math.sqrt(mean_squared_error(test[target],prediction))
        if not math.isclose(score,record['test_metrics'][metric],rel_tol=1e-7,abs_tol=1e-7):return False
        scores[record['name']]=score
    selected=state['analysis_results']['model_comparison']['best_model']
    if len(scores)<2 or selected not in scores:return False
    optimum=max(scores.values()) if metric=='accuracy' else min(scores.values())
    return math.isclose(scores[selected],optimum,rel_tol=1e-7,abs_tol=1e-7)


def run(folder):
    from main import run_datapilot
    from graph import build_datapilot_graph
    from core.agent3_config import settings as output
    from core.agent5_config import settings as memory
    from agents.agent5_memory_qa.agent import ask_agent5
    from agents.agent5_memory_qa.stores.memory_store import MemoryStore
    from agents.agent5_memory_qa.query.retrieve import retrieve
    manifest=json.loads((folder/'manifest.json').read_text())
    output.OUTPUT_DIR=folder/'outputs';memory.MEMORY_DIR=folder/'memory'
    rows=[]
    for case in manifest['cases']:
        path=folder/'runs'/f"{case['id']}.json"
        if path.exists(): rows.append(json.loads(path.read_text()));continue
        start=time.perf_counter(); log=io.StringIO(); row={'id':case['id'],'question':case.get('question',case.get('fault'))}
        try:
            with redirect_stdout(log),redirect_stderr(log):
                if 'fault' in case:
                    row.update(failure_case(folder,case['fault']))
                else:
                    state=run_datapilot(case['path'],case['question'])
                    row['workflow_seconds']=time.perf_counter()-start
                    row['status']=state.get('workflow_status');row['errors']=state.get('errors') or []
                    understood=state.get('question_analysis') or {};plan=state.get('analysis_plan') or {}
                    row['business_understanding']=understood.get('problem_type')==case['problem_type'] and understood.get('target_variable')==case['target']
                    row['plan_valid']=any(s.get('action')==case['operation'] for s in plan.get('analysis_steps',[])) and state.get('workflow_status')=='completed'
                    row['analytical_correct']=analytical_check(state,case['gold'],case['operation'])
                    if case['gold']['kind']=='model':row['model_selection_correct']=model_check(state,pd.read_csv(case['path']),case['target'],case['problem_type'])
                    row['report_status']=(state.get('report_results') or {}).get('status')
                    if state.get('memory_access_token'):
                        q=case['followup']; response=ask_agent5(q,state['run_id'],state['memory_access_token'])
                        value=case['gold'].get('value')
                        if case['gold']['kind']=='model':
                            expected=state['analysis_results']['model_comparison']['best_model'];match=expected not in {'none','unknown',''} and expected in response['answer']
                        else:
                            if case['gold']['kind']=='forecast':value=(state['analysis_results'].get('future_forecast') or {}).get('total_prediction')
                            match=value is not None and numeric_match(response['answer'],value)
                        row['final_answer_correct']=response['status']=='answered' and match and bool(response['citations']) and response['numbers_verified']
                        row['qa_response']=response
                        chunks,_,_=MemoryStore().load_run(state['run_id'],state['memory_access_token'])
                        found=retrieve(q,chunks,6)
                        row['retrieval_hit']=any(numeric_match(c.text,value) if value is not None else state['analysis_results']['model_comparison']['best_model'] in c.text for c,_ in found)
                    else:row.update(final_answer_correct=False,retrieval_hit=False)
                    row['task_success']=row['business_understanding'] and row['plan_valid'] and row['analytical_correct'] and row['final_answer_correct'] and row['report_status']=='completed' and row.get('model_selection_correct',True)
                    write(folder/'states'/path.name,{k:v for k,v in state.items() if k not in {'dataset','memory_access_token'}})
        except Exception as error:
            row.update(task_success=False,exception_type=type(error).__name__,exception=str(error))
        row['elapsed_seconds']=time.perf_counter()-start
        path.parent.mkdir(parents=True,exist_ok=True);write(path,row)
        (folder/'logs').mkdir(exist_ok=True);(folder/'logs'/f"{case['id']}.log").write_text(log.getvalue(),encoding='utf-8')
        rows.append(row)
        print(case['id'],round(row['elapsed_seconds'],2),row.get('status'),row.get('task_success'),row.get('exception_type',''),flush=True)
    normal=[r for r in rows if 'failure_detected' not in r];faults=[r for r in rows if 'failure_detected' in r]
    models=[r for r in normal if 'model_selection_correct' in r]
    def pct(items,key):return 100*sum(bool(r.get(key)) for r in items)/len(items) if items else None
    metrics={'business_understanding_accuracy':pct(normal,'business_understanding'),'analysis_plan_validity':pct(normal,'plan_valid'),
             'analytical_result_accuracy':pct(normal,'analytical_correct'),'ml_model_selection_accuracy':pct(models,'model_selection_correct'),
             'final_answer_accuracy':pct(normal,'final_answer_correct'),'retrieval_recall':pct(normal,'retrieval_hit'),
             'failure_detection_recall':pct(faults,'failure_detected'),'end_to_end_task_success':pct(rows,'task_success'),
             'mean_latency_seconds':sum(r.get('workflow_seconds',r['elapsed_seconds']) for r in rows)/len(rows)}
    gates={k:(metrics[k]<=v if k=='mean_latency_seconds' else metrics[k]>=v) for k,v in manifest['targets'].items()}
    result={'metrics':metrics,'targets':manifest['targets'],'target_met':gates,'denominators':{'normal_workflows':len(normal),'model_selection':len(models),'fault_injections':len(faults),'total_tasks':len(rows)},'rows':rows,'manifest':manifest}
    write(folder/'results.json',result)
    pd.DataFrame([{'Metric':k,'Target':manifest['targets'][k],'Measured':v,'Target_met':gates[k]} for k,v in metrics.items()]).to_csv(folder/'metrics.csv',index=False)
    print(json.dumps({'metrics':metrics,'target_met':gates},indent=2))


def failure_case(folder,fault):
    from main import run_datapilot
    from graph import build_datapilot_graph
    source=ROOT/'uploads/edf1785ce25f4204914c6c7d53708768.csv'
    path=folder/'datasets'/f'fault_{fault}.csv'
    question='Calculate mean Revenue.'
    if fault in {'empty_question','missing_file','empty_dataset'}:
        path.write_text('Revenue\n',encoding='utf-8')
        try:
            state=run_datapilot(str(folder/'does_not_exist.csv') if fault=='missing_file' else str(path if fault=='empty_dataset' else source),'' if fault=='empty_question' else question)
            detected=state.get('workflow_status')=='error' and bool(state.get('errors'))
        except (ValueError,FileNotFoundError):detected=True
    elif fault in {'unknown_column','vague_question'}:
        question='Calculate mean ImaginaryField.' if fault=='unknown_column' else 'Why are sales bad?'
        state=run_datapilot(str(source),question);detected=state.get('workflow_status')=='needs_clarification'
    elif fault in {'constant_correlation','one_class'}:
        frame=pd.DataFrame({'Revenue':[1.]*40,'Cost':range(40),'Churn':['Yes']*40})
        frame.to_csv(path,index=False)
        question='Calculate correlation between Revenue and Cost.' if fault=='constant_correlation' else 'Classify Churn using Revenue and Cost.'
        state=run_datapilot(str(path),question);detected=state.get('workflow_status') in {'error','partial'} and bool(state.get('errors'))
    elif fault=='upstream_exception':
        with patch('graph.run_agent1',side_effect=ValueError('Injected data-loading failure')):
            state=build_datapilot_graph().invoke({'file_path':str(source),'business_question':question})
        detected=state.get('workflow_status')=='error' and state.get('memory_results',{}).get('status')=='skipped'
    else:
        from agents.agent2_analysis_planning.agent2 import generate_analysis_plan
        from unittest.mock import Mock
        from tests.test_agent3 import make_plan
        raw=make_plan();raw['analysis_steps'][0]['action']='arbitrary_python' if fault=='invalid_plan_operation' else 'group_aggregation'
        if fault=='missing_plan_column':raw['analysis_steps'][0]['inputs']=['missing','revenue']
        llm=Mock();llm.bind.return_value=llm;llm.invoke.return_value=Mock(content=json.dumps(raw),response_metadata={})
        try:generate_analysis_plan({'business_question':'Compare revenue by region','columns':[{'name':'region'},{'name':'revenue'}]},llm=llm);detected=False
        except RuntimeError:detected=llm.invoke.call_count==3
    return {'failure_detected':detected,'task_success':detected,'status':'handled' if detected else 'missed'}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('folder',type=Path);parser.add_argument('--prepare',action='store_true')
    args=parser.parse_args();folder=args.folder.resolve();folder.mkdir(parents=True,exist_ok=True)
    prepare(folder) if args.prepare else run(folder)
