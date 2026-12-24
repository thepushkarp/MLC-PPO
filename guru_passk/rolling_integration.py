"""GPU end-to-end check of rolling request IDs, adapter use and saved queue tasks."""
import copy
import json
import os

from guru_passk.config import ROOT
from guru_passk.generate import Generator,normalize_cuda_visibility
from guru_passk.io import load_manifest,read_gzip
from guru_passk import queue
from guru_passk.rolling import RollingGenerator


def main():
    normalize_cuda_visibility()
    os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn')
    os.environ.setdefault('NUMBA_NUM_THREADS','2')
    original=load_manifest();results=[];replay=None
    for family in original['families']:
        manifest=copy.deepcopy(original);manifest['families'][family]['response_cap']=512
        root=ROOT/'throughput_pilot'/f'integration-{os.environ["PBS_JOBID"]}'/family
        root.mkdir(parents=True,exist_ok=True)
        tasks=[dict(id=benchmark,family=family,policy=family+'--mean',benchmark=benchmark,indices=[0])
               for benchmark in ['guru','math500']]
        queue.initialize(tasks,root=root)
        first=queue.claim('generate','integration',root=root)
        generator=Generator(manifest)
        try:
            RollingGenerator(generator,'integration',pool_size=32,root=root).run(first)
            if family=='smollm3':
                from guru_passk.trace_replay import benchmark
                replay=benchmark(generator,family)
        finally:generator.close()
        if queue.counts(root)!= {'generated':2}:raise RuntimeError('Integration queue not completed')
        for task in tasks:
            rows=read_gzip(root/'completions'/task['id']/'batch-00000.jsonl.gz')
            if len(rows)!=8 or {row['sample'] for row in rows}!=set(range(8)):
                raise RuntimeError('Integration response identities incorrect')
        results.append({'family':family,'tasks':2,'responses':16,'passed':True})
        print(json.dumps(results[-1]),flush=True)
    (ROOT/'throughput_pilot/integration.json').write_text(json.dumps({'passed':True,'families':results,
              'trace_replay':replay},indent=2)+'\n')


if __name__=='__main__':main()
