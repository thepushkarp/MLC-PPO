"""Parallel drafted generation, with frozen policies and resumable atomic batches."""
import argparse
import copy
import gc
import json
import os
from pathlib import Path
import time
import traceback
import subprocess

from guru_passk.config import ROOT
from guru_passk.io import load_manifest,prepared,sample_seed,read_gzip,write_gzip
from guru_passk import queue

def normalize_cuda_visibility():
    assigned=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')[0]
    if assigned.startswith('GPU-'):
        devices=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader,nounits'],text=True)
        matches=[line.split(',')[0].strip() for line in devices.splitlines()
                 if line.split(',')[1].strip()==assigned]
        if len(matches)!=1:raise RuntimeError(f'Cannot map PBS GPU assignment {assigned}')
        os.environ['CUDA_VISIBLE_DEVICES']=matches[0]
        os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID'


class Generator:
    def __init__(self, manifest, honor_backend_config=True):
        self.manifest=manifest;self.family=None;self.engine=None;self.adapter_id=0;self.tokenizer=None
        self.honor_backend_config=honor_backend_config;self.active_draft_method=None

    def close(self):
        if self.engine is not None:
            self.engine.llm_engine.engine_core.shutdown()
            self.engine=None
            self.tokenizer=None
            gc.collect()
            import torch
            if torch.cuda.is_initialized():torch.cuda.empty_cache()

    def activate(self, family):
        cfg=self.manifest['families'][family]
        speculative=copy.deepcopy(cfg['speculative_config'])
        backend_path=ROOT/'backends.json'
        if self.honor_backend_config and backend_path.exists():
            backend=json.loads(backend_path.read_text()).get(family,{})
            if backend.get('drafting') is False:speculative=None
        method=speculative['method'] if speculative else 'none'
        if self.family==family and self.engine is not None and self.active_draft_method==method:return 0.
        self.close()
        from vllm import LLM
        maximum=cfg['max_num_seqs']*4
        sizes=sorted({n for n in [1,2,4,8,16,24,32,48,64,96,128] if n<=maximum}|{maximum})
        kwargs=dict(model=cfg['model'],revision=cfg['revision'],dtype='bfloat16',
                    enable_lora=True,max_lora_rank=32,max_loras=1,max_cpu_loras=1,
                    max_model_len=cfg['max_model_len'],max_num_seqs=cfg['max_num_seqs'],
                    max_num_batched_tokens=4096,gpu_memory_utilization=.90 if family=='olmo3' else .85,
                    enable_prefix_caching=True,skip_tokenizer_init=True,seed=self.manifest['seed'],
                    speculative_config=speculative,disable_log_stats=False,
                    compilation_config={'cudagraph_capture_sizes':sizes})
        start=time.monotonic();self.engine=LLM(**kwargs);self.family=family
        self.active_draft_method=method
        from transformers import AutoTokenizer
        self.tokenizer=AutoTokenizer.from_pretrained(cfg['model'],revision=cfg['revision'],local_files_only=True)
        return time.monotonic()-start

    def generate(self, task, pilot=False):
        from transformers import AutoTokenizer
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest
        family=task['family'];policy=self.manifest['policies'][task['policy']]
        cfg=self.manifest['families'][family]
        rows=prepared(family,task['benchmark'])
        samples=2 if pilot else self.manifest['samples']
        cap=512 if pilot else cfg['response_cap']
        base=ROOT/('pilot_completions' if pilot else 'completions')/task['id']
        base.mkdir(parents=True,exist_ok=True)
        items=[{'index':index,'sample':sample,'seed':sample_seed(family,task['benchmark'],index,sample,self.manifest['seed'])}
               for index in task['indices'] for sample in range(samples)]
        start=time.monotonic();initialization=self.activate(family)
        tokenizer=self.tokenizer
        if self.engine.reset_prefix_cache(reset_running_requests=True) is False:
            raise RuntimeError('Cannot clear prefix cache before policy switch')
        self.adapter_id+=1
        adapter=LoRARequest(task['policy'],self.adapter_id,policy['adapter']) if policy['adapter'] else None
        generated=0;generation_seconds=0.;completed=[]
        try:
            for offset in range(0,len(items),32):
                batch=items[offset:offset+32];path=base/f'batch-{offset:05d}.jsonl.gz'
                if path.exists():
                    values=read_gzip(path)
                    if [(x['index'],x['sample'],x['seed']) for x in values] != [(x['index'],x['sample'],x['seed']) for x in batch]:
                        raise ValueError('Existing batch does not match the frozen evaluation plan')
                    completed.extend(values);continue
                params=[SamplingParams(temperature=self.manifest['temperature'],top_p=self.manifest['top_p'],
                         top_k=cfg['top_k'],max_tokens=cap,seed=item['seed'],ignore_eos=True,
                         stop_token_ids=cfg['stop_token_ids'],include_stop_str_in_output=True,
                         detokenize=False) for item in batch]
                began=time.monotonic()
                outputs=self.engine.generate([{'prompt_token_ids':rows[item['index']]['prompt_ids']} for item in batch],
                    params,lora_request=adapter,use_tqdm=False)
                generation_seconds+=time.monotonic()-began
                values=[]
                for item,out in zip(batch,outputs):
                    result=out.outputs[0];tokens=list(result.token_ids)
                    assert list(out.prompt_token_ids)==rows[item['index']]['prompt_ids']
                    assert 0<len(tokens)<=cap
                    values.append({**item,'policy':task['policy'],'benchmark':task['benchmark'],
                        'question_id':rows[item['index']]['question_id'],'tokens':tokens,
                        'completion':tokenizer.decode(tokens,skip_special_tokens=True),
                        'finish_reason':result.finish_reason,'completion_tokens':len(tokens),
                        'draft_method':self.active_draft_method})
                    generated+=len(tokens)
                write_gzip(path,values);completed.extend(values)
                print('generated',task['policy'],task['benchmark'],task['id'],len(completed),'/',len(items),flush=True)
            if len(completed)!=len(items):raise ValueError('Generation batch is incomplete')
            spec_metrics={}
            for metric in self.engine.get_metrics():
                if 'spec_decode' in metric.name:
                    if hasattr(metric,'value'):spec_metrics[metric.name]=float(metric.value)
                    elif hasattr(metric,'values'):spec_metrics[metric.name]=[float(x) for x in metric.values]
            info={'task':task,'responses':len(completed),'new_generated_tokens':generated,
                  'all_generated_tokens':sum(x['completion_tokens'] for x in completed),
                  'initialization_seconds':initialization,'generation_seconds':generation_seconds,
                  'task_seconds':time.monotonic()-start,'speculative_config':cfg['speculative_config'],
                  'speculative_metrics_cumulative':spec_metrics,'pilot':pilot,'response_cap':cap}
            info['actual_draft_method']=self.active_draft_method
            info['draft_methods_present']=sorted({value.get('draft_method','unknown') for value in completed})
            if self.active_draft_method=='none':info['speculative_config']=None
            (base/'generation.json').write_text(json.dumps(info,indent=2)+'\n')
            return info
        finally:
            self.engine.reset_prefix_cache(reset_running_requests=True)
            if adapter is not None:self.engine.llm_engine.remove_lora(self.adapter_id)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--pilot',choices=['qwen4b','smollm3','olmo3','qwen17','phi4'])
    args=parser.parse_args();normalize_cuda_visibility()
    os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn')
    os.environ.setdefault('NUMBA_NUM_THREADS','2')
    manifest=load_manifest();generator=Generator(manifest)
    try:
        if args.pilot:
            family=args.pilot
            rows=prepared(family,'guru');indices=[i for i,row in rows.items() if row['domain']=='math'][:2]
            task={'id':'pilot-'+family,'family':family,'policy':family+'--mean','benchmark':'guru','indices':indices}
            info=generator.generate(task,pilot=True)
            from guru_passk.score import score_task
            result=score_task(task,pilot=True)
            if result['errors']:raise RuntimeError('Pilot verifier calls failed')
            from guru_experiment.sandbox_verifier import score
            if score('math__math','\\boxed{42}','42',{}) != 1.:
                raise RuntimeError('Known-positive reward check failed')
            (ROOT/'pilots').mkdir(exist_ok=True)
            (ROOT/'pilots'/(family+'.json')).write_text(json.dumps({'passed':True,'generation':info,'scoring':result},indent=2)+'\n')
        else:
            owner=os.environ['PBS_JOBID'];deadline=time.monotonic()+48*3600
            while time.monotonic()<deadline and not (ROOT/'STOP').exists():
                task=queue.claim('generate',owner,generator.family)
                if task is None:break
                try:
                    settings_path=ROOT/'scheduler.json'
                    settings=json.loads(settings_path.read_text()) if settings_path.exists() else {}
                    if settings.get('mode')=='rolling':
                        from guru_passk.rolling import RollingGenerator
                        RollingGenerator(generator,owner,pool_size=int(settings.get('request_pool',128))).run(task)
                    else:
                        generator.generate(task);queue.finish(task,'generated')
                except Exception:
                    queue.fail_owned_generation(owner,traceback.format_exc());raise
    finally:generator.close()


if __name__=='__main__':main()
