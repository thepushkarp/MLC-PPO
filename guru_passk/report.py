"""Publish incremental pass@k tables, with complete-question denominators."""
import collections
import csv
import datetime
import json
from pathlib import Path
import numpy as np
from guru_passk.config import ROOT
from guru_passk.io import load_manifest
from guru_passk.queue import connection,counts


def build_report():
    manifest=load_manifest();db=connection()
    tasks=[dict(row) for row in db.execute('SELECT * FROM tasks WHERE status="done"')]
    db.close();groups=collections.defaultdict(dict)
    for task in tasks:
        path=ROOT/'task_summaries'/(task['id']+'.json')
        result=json.loads(path.read_text())
        for question in result['questions']:
            target=groups[task['policy'],task['benchmark']]
            if question['index'] in target:raise ValueError('Duplicate scored question')
            target[question['index']]=question
    rows=[]
    for policy,settings in manifest['policies'].items():
        family=settings['family']
        for benchmark in manifest['benchmarks']:
            items=list(groups[policy,benchmark].values())
            expected=manifest['expected_questions'][family+':'+benchmark]
            row={'family':family,'model':manifest['families'][family]['model'],
                 'method':settings['method'],'training_tokens':settings['training_tokens'],
                 'checkpoint_step':settings['checkpoint_step'],'benchmark':benchmark,
                 'questions_completed':len(items),'questions_expected':expected,
                 'complete':len(items)==expected,'samples_per_question':manifest['samples']}
            for k in manifest['reported_k']:
                row[f'pass_at_{k}']=sum(x['pass_at_k'][str(k)] for x in items)/len(items) if items else None
            row['mean_reward']=sum(x['average_reward'] for x in items)/len(items) if items else None
            row['generated_tokens_scored']=sum(x['completion_tokens'] for x in items)
            row['average_response_tokens']=row['generated_tokens_scored']/(len(items)*manifest['samples']) if items else None
            rows.append(row)
    out=ROOT/'reports';out.mkdir(exist_ok=True)
    with (out/'pass_at_k.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    status={'timestamp':datetime.datetime.now().astimezone().isoformat(),'task_counts':counts(),
            'policies':len(manifest['policies']),'planned_completions':manifest['planned_completions'],
            'scored_complete_question_samples':sum(x['questions_completed']*manifest['samples'] for x in rows),
            'completed_policy_benchmarks':sum(x['complete'] for x in rows),'policy_benchmarks':len(rows),
            'note':'Partial rows are not comparisons on common completed subsets. Verifier errors never become incorrect answers.'}
    temporary=ROOT/'status.tmp';temporary.write_text(json.dumps(status,indent=2)+'\n');temporary.replace(ROOT/'status.json')
    if all(x['complete'] for x in rows):
        confidence=[];rng=np.random.default_rng(20261215)
        for (policy,benchmark),items in groups.items():
            values=list(items.values());indices=rng.integers(0,len(values),size=(1000,len(values)))
            for k in manifest['reported_k']:
                scores=np.array([x['pass_at_k'][str(k)] for x in values])
                samples=scores[indices].mean(1);lo,hi=np.quantile(samples,[.025,.975])
                confidence.append({'policy':policy,'benchmark':benchmark,'k':k,'estimate':float(scores.mean()),
                                   'lower95':float(lo),'upper95':float(hi),'resampling':'problems; conditional on fixed trained checkpoint'})
        (out/'problem_bootstrap_intervals.json').write_text(json.dumps(confidence,indent=2)+'\n')
    return status


if __name__=='__main__':print(json.dumps(build_report(),indent=2))
