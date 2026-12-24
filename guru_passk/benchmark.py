"""Matched bounded pilot: static batches, rolling requests, and drafting ablation."""
import copy
import json
import os
from pathlib import Path
import time

from guru_passk.config import ROOT
from guru_passk.generate import Generator,normalize_cuda_visibility
from guru_passk.io import load_manifest,prepared,sample_seed,write_gzip
from guru_passk.rolling import drive


def main():
    normalize_cuda_visibility()
    os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn')
    os.environ.setdefault('NUMBA_NUM_THREADS','2')
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.lora.request import LoRARequest
    family=os.environ.get('FAMILY','smollm3');manifest=load_manifest();cfg=manifest['families'][family]
    directory=ROOT/'throughput_pilot';directory.mkdir(exist_ok=True)
    items=[]
    for benchmark in ['guru','math500','gpqa_diamond','zebra']:
        for row in list(prepared(family,benchmark).values())[:4]:
            for sample in range(8):
                items.append({'row':row,'benchmark':benchmark,'sample':sample,
                    'seed':sample_seed(family,benchmark,row['index'],sample,manifest['seed'])})
    cap=512
    def params(item):
        return SamplingParams(temperature=manifest['temperature'],top_p=manifest['top_p'],
            top_k=cfg['top_k'],seed=item['seed'],max_tokens=cap,ignore_eos=True,
            stop_token_ids=cfg['stop_token_ids'],include_stop_str_in_output=True,
            detokenize=False,output_kind=RequestOutputKind.FINAL_ONLY)
    reports=[]
    for drafting,modes in [(True,['static32','rolling128']),(False,['rolling128'])]:
        settings=copy.deepcopy(manifest)
        if not drafting:settings['families'][family]['speculative_config']=None
        generator=Generator(settings,honor_backend_config=False)
        try:
            generator.activate(family)
            generator.adapter_id=1
            adapter=LoRARequest('benchmark-mean',1,manifest['policies'][family+'--mean']['adapter'])
            warm=[params(item) for item in items[:2]]
            for value in warm:value.max_tokens=32
            generator.engine.generate([{'prompt_token_ids':x['row']['prompt_ids']} for x in items[:2]],
                warm,lora_request=adapter,use_tqdm=False)
            for mode in modes:
                generator.engine.reset_prefix_cache(reset_running_requests=True)
                outputs=[];began=time.monotonic()
                if mode=='static32':
                    for offset in range(0,len(items),32):
                        batch=items[offset:offset+32]
                        outputs.extend(generator.engine.generate([{'prompt_token_ids':x['row']['prompt_ids']} for x in batch],
                            [params(x) for x in batch],lora_request=adapter,use_tqdm=False))
                else:
                    pending=iter(items)
                    drive(generator.engine.llm_engine,lambda:next(pending,None),params,
                          lambda item,output:outputs.append(output),128,adapter)
                elapsed=time.monotonic()-began
                if len(outputs)!=len(items) or any(not x.finished or not x.outputs[0].token_ids for x in outputs):
                    raise RuntimeError('Throughput pilot returned incomplete outputs')
                tokens=sum(len(x.outputs[0].token_ids) for x in outputs)
                result={'family':family,'mode':mode,'drafting':drafting,'responses':len(outputs),
                        'generated_tokens':tokens,'seconds':elapsed,'tokens_per_second':tokens/elapsed,
                        'pilot_response_cap':cap,'production_response_cap':cfg['response_cap'],
                        'note':'Bounded pilot, not a prediction of full-length evaluation speedup.'}
                reports.append(result)
                print(json.dumps(result),flush=True)
                (directory/(family+'.progress.json')).write_text(json.dumps(reports,indent=2)+'\n')
        finally:generator.close()
    result={'passed':True,'runs':reports,
            'rolling_vs_static_speedup':reports[1]['tokens_per_second']/reports[0]['tokens_per_second'],
            'ngram_vs_no_draft_speedup':reports[1]['tokens_per_second']/reports[2]['tokens_per_second'],
            'production_drafting':'Retained as requested, independently of this diagnostic.'}
    (directory/(family+'.json')).write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
