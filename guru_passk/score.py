"""Grade saved samples off-GPU with the existing isolated GURU verifiers."""
import argparse
import collections
import json
import math
import os
import time
import traceback
from guru_passk.config import ROOT
from guru_passk.io import load_manifest,prepared,read_gzip,write_gzip
from guru_passk.metrics import summarize_question
from guru_passk import queue


def score_task(task,pilot=False):
    from guru_experiment.sandbox_verifier import score
    manifest=load_manifest();samples=2 if pilot else manifest['samples']
    rows=prepared(task['family'],task['benchmark'])
    base=ROOT/('pilot_completions' if pilot else 'completions')/task['id']
    path=ROOT/('pilot_scored' if pilot else 'scored')/(task['id']+'.jsonl.gz')
    known={(x['index'],x['sample']):x for x in read_gzip(path)} if path.exists() else {}
    outcomes=[];seen=set()
    for batch in sorted(base.glob('batch-*.jsonl.gz')):
        for value in read_gzip(batch):
            key=(value['index'],value['sample'])
            if key in seen:raise ValueError('Duplicate generated sample')
            seen.add(key);row=rows[value['index']]
            if key in known and known[key]['error'] is None:
                outcomes.append(known[key]);continue
            text=value['completion']
            if not row['score_full_response'] and '</think>' in text:text=text.rsplit('</think>',1)[-1]
            reward=error=None
            for attempt in range(2):
                try:
                    reward=float(score(row['data_source'],text,row['gold'],row['extra_info']))
                    if not math.isfinite(reward) or not 0<=reward<=1:raise ValueError('Invalid verifier reward')
                    error=None;break
                except Exception as exc:
                    error=f'{type(exc).__name__}: {exc}'
                    reward=None
            outcomes.append({key:value[key] for key in ['index','sample','seed','question_id','completion_tokens','finish_reason']}|
                            {'reward':reward,'error':error})
    expected={(index,sample) for index in task['indices'] for sample in range(samples)}
    if seen!=expected:raise ValueError('Cannot score an incomplete generation task')
    write_gzip(path,outcomes)
    errors=sum(x['error'] is not None for x in outcomes)
    summaries=[]
    if not errors:
        for index in task['indices']:
            items=[x for x in outcomes if x['index']==index]
            summaries.append({'index':index,'question_id':rows[index]['question_id'],
                              'domain':rows[index]['domain'],**summarize_question(items,samples)})
    result={'task':task,'responses':len(outcomes),'errors':errors,'questions':summaries,'pilot':pilot}
    directory=ROOT/('pilot_summaries' if pilot else 'task_summaries');directory.mkdir(exist_ok=True)
    (directory/(task['id']+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.parse_args()
    owner=os.environ['PBS_JOBID'];deadline=time.monotonic()+48*3600
    while time.monotonic()<deadline and not (ROOT/'STOP').exists():
        task=queue.claim('score',owner)
        if task is None:
            counts=queue.counts()
            if not any(counts.get(s,0) for s in ['pending','running','generated']):break
            time.sleep(10);continue
        try:
            result=score_task(task)
            queue.finish(task,'done' if result['errors']==0 else 'failed_scoring',
                         None if result['errors']==0 else 'Verifier errors; preserved separately from incorrect answers')
        except Exception:
            queue.finish(task,'failed_scoring',traceback.format_exc());raise


if __name__=='__main__':main()
