"""Longer matched drafting comparison; select a backend per family, retaining policy."""
import copy
import json
import os
import time

from guru_passk.config import ROOT
from guru_passk.generate import Generator,normalize_cuda_visibility
from guru_passk.io import load_manifest,prepared,sample_seed
from guru_passk.rolling import drive


def main():
    normalize_cuda_visibility()
    os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn')
    os.environ.setdefault('NUMBA_NUM_THREADS','2')
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.lora.request import LoRARequest
    manifest=load_manifest();directory=ROOT/'throughput_pilot';directory.mkdir(exist_ok=True)
    results={}
    for family in ['smollm3','olmo3']:
        cfg=manifest['families'][family];items=[]
        for benchmark in ['guru','math500','gpqa_diamond','zebra']:
            row=next(iter(prepared(family,benchmark).values()))
            for sample in range(8 if family=='smollm3' else 4):
                items.append({'row':row,'seed':sample_seed(family,benchmark,row['index'],sample,manifest['seed'])})
        def params(item,cap=4096):
            return SamplingParams(temperature=manifest['temperature'],top_p=manifest['top_p'],
                top_k=cfg['top_k'],seed=item['seed'],max_tokens=cap,ignore_eos=True,
                stop_token_ids=cfg['stop_token_ids'],include_stop_str_in_output=True,
                detokenize=False,output_kind=RequestOutputKind.FINAL_ONLY)
        runs=[]
        for drafting in [True,False]:
            settings=copy.deepcopy(manifest)
            if not drafting:settings['families'][family]['speculative_config']=None
            generator=Generator(settings,honor_backend_config=False)
            try:
                generator.activate(family)
                adapter=LoRARequest('backend-pilot',1,manifest['policies'][family+'--mean']['adapter'])
                generator.engine.generate([{'prompt_token_ids':x['row']['prompt_ids']} for x in items[:2]],
                    [params(x,32) for x in items[:2]],lora_request=adapter,use_tqdm=False)
                generator.engine.reset_prefix_cache(reset_running_requests=True)
                outputs=[];iterator=iter(items);began=time.monotonic()
                drive(generator.engine.llm_engine,lambda:next(iterator,None),params,
                      lambda item,output:outputs.append(output),128,adapter)
                elapsed=time.monotonic()-began
                if len(outputs)!=len(items) or any(not x.finished or not 0<len(x.outputs[0].token_ids)<=4096 for x in outputs):
                    raise RuntimeError('Incomplete backend validation')
                tokens=sum(len(x.outputs[0].token_ids) for x in outputs)
                run={'drafting':drafting,'responses':len(outputs),'tokens':tokens,'seconds':elapsed,
                     'tokens_per_second':tokens/elapsed,'pilot_cap':4096,'production_cap':cfg['response_cap']}
                runs.append(run);print(family,json.dumps(run),flush=True)
                (directory/(family+'-backends.progress.json')).write_text(json.dumps(runs,indent=2)+'\n')
            finally:generator.close()
        ratio=runs[1]['tokens_per_second']/runs[0]['tokens_per_second']
        # Require a margin before changing a previously requested implementation.
        short_path=directory/(family+'.json')
        short=json.loads(short_path.read_text()) if short_path.exists() else {}
        short_ratio=1/max(short.get('ngram_vs_no_draft_speedup',1),1e-9)
        selected=not (ratio>=1.10 or (ratio>=1.05 and short_ratio>=1.10))
        results[family]={'drafting':selected,'no_draft_speedup':ratio,'runs':runs,'validated':True,
                         'shorter_no_draft_speedup':short_ratio,
                         'selection_rule':'Disable at 10% longer-pilot gain, or 5% longer plus an independent shorter-pilot gain of 10%.'}
        path=ROOT/'backends.json';backends=json.loads(path.read_text()) if path.exists() else {}
        backends[family]=results[family];backends['qwen4b']={'drafting':True,'method':'eagle3'}
        path.write_text(json.dumps(backends,indent=2)+'\n')
    (directory/'backends.json').write_text(json.dumps({'passed':True,'families':results},indent=2)+'\n')


if __name__=='__main__':main()
