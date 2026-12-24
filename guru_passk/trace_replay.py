"""Replay observed response-length variability for a bounded scheduling benchmark."""
import json
import math
import sqlite3
import time

from guru_passk.config import ROOT
from guru_passk.io import read_gzip,prepared
from guru_passk.rolling import drive


def benchmark(generator,family):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.lora.request import LoRARequest
    manifest=generator.manifest;cfg=manifest['families'][family];items=[]
    db=sqlite3.connect(ROOT/'tasks.sqlite')
    for benchmark in ['guru','math500','gpqa_diamond','zebra']:
        row=db.execute('SELECT id FROM tasks WHERE policy=? AND benchmark=? AND status="done" ORDER BY priority LIMIT 1',
                       (family+'--mean',benchmark)).fetchone()
        if row is None:raise RuntimeError('Trace-replay source task is unavailable')
        rows=prepared(family,benchmark)
        for value in read_gzip(ROOT/'completions'/row[0]/'batch-00000.jsonl.gz'):
            items.append({'row':rows[value['index']],'seed':value['seed'],
                          'cap':max(32,min(1024,math.ceil(value['completion_tokens']/16)))})
    db.close()
    generator.adapter_id+=1
    adapter=LoRARequest('trace-replay',generator.adapter_id,manifest['policies'][family+'--mean']['adapter'])
    def params(item):
        return SamplingParams(temperature=manifest['temperature'],top_p=manifest['top_p'],
            top_k=cfg['top_k'],seed=item['seed'],max_tokens=item['cap'],ignore_eos=True,
            stop_token_ids=cfg['stop_token_ids'],include_stop_str_in_output=True,
            detokenize=False,output_kind=RequestOutputKind.FINAL_ONLY)
    results=[]
    try:
        for mode in ['static32','rolling128']:
            generator.engine.reset_prefix_cache(reset_running_requests=True)
            outputs=[];began=time.monotonic()
            if mode=='static32':
                for offset in range(0,len(items),32):
                    batch=items[offset:offset+32]
                    outputs.extend(generator.engine.generate([{'prompt_token_ids':x['row']['prompt_ids']} for x in batch],
                        [params(x) for x in batch],lora_request=adapter,use_tqdm=False))
            else:
                iterator=iter(items)
                drive(generator.engine.llm_engine,lambda:next(iterator,None),params,
                      lambda item,output:outputs.append(output),128,adapter)
            elapsed=time.monotonic()-began
            if len(outputs)!=len(items):raise RuntimeError('Incomplete replay')
            tokens=sum(len(output.outputs[0].token_ids) for output in outputs)
            result={'mode':mode,'responses':len(outputs),'generated_tokens':tokens,'seconds':elapsed,
                    'tokens_per_second':tokens/elapsed,'source':'actual completed mean-policy responses',
                    'response_length_scale':16,'pilot_only':True,'production_limits':'unchanged'}
            results.append(result);print('TRACE_REPLAY',json.dumps(result),flush=True)
    finally:
        generator.engine.reset_prefix_cache(reset_running_requests=True)
        generator.engine.llm_engine.remove_lora(generator.adapter_id)
    return {'runs':results,'speedup':results[1]['tokens_per_second']/results[0]['tokens_per_second'],
            'note':'Observed-length replay shortened 16-fold for timing; not a measured full-suite speedup.'}


def main():
    import os
    from guru_passk.generate import Generator,normalize_cuda_visibility
    from guru_passk.io import load_manifest
    normalize_cuda_visibility()
    os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn')
    os.environ.setdefault('NUMBA_NUM_THREADS','2')
    generator=Generator(load_manifest(),honor_backend_config=False)
    try:
        generator.activate('smollm3')
        result=benchmark(generator,'smollm3');result['passed']=True
        (ROOT/'throughput_pilot/trace_replay.json').write_text(json.dumps(result,indent=2)+'\n')
    finally:generator.close()


if __name__=='__main__':main()
