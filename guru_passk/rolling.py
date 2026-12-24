"""Bounded rolling requests with per-response checkpoints and unchanged task IDs."""
from collections import deque
import json
from pathlib import Path
import time

from guru_passk.config import ROOT
from guru_passk.io import prepared, sample_seed, read_gzip, write_gzip
from guru_passk import queue


def drive(engine, take, params, completed, pool_size, adapter=None):
    """Use vLLM's normal engine loop, replenishing requests before the pool drains."""
    active={};serial=0;empty=False;measurements=[]
    while active or not empty:
        while len(active)<pool_size and not empty:
            item=take()
            if item is None:
                empty=True;break
            request_id=f'rolling-{serial}';serial+=1
            engine.add_request(request_id,{'prompt_token_ids':item['row']['prompt_ids']},
                               params(item),lora_request=adapter)
            active[request_id]=item
        if not active:break
        outputs=engine.step()
        for output in outputs:
            if not output.finished:continue
            item=active.pop(output.request_id)
            completed(item,output)
            # There may now be room for another task even if the producer was empty.
            empty=False
        if outputs:
            measurements.append(len(active))
    return {'submitted':serial,'completion_events':len(measurements)}


class RollingGenerator:
    def __init__(self, generator, owner, pool_size=128, root=ROOT):
        self.generator=generator;self.owner=owner;self.pool_size=pool_size;self.root=Path(root)
        self.states={};self.ready=deque();self.first=None;self.started=None
        self.rows_cache={}

    def add_task(self, task):
        manifest=self.generator.manifest;family=task['family'];samples=manifest['samples']
        cache_key=(family,task['benchmark'])
        if cache_key not in self.rows_cache:
            self.rows_cache[cache_key]=prepared(family,task['benchmark'])
        rows=self.rows_cache[cache_key]
        items=[{'index':index,'sample':sample,
                'seed':sample_seed(family,task['benchmark'],index,sample,manifest['seed'])}
               for index in task['indices'] for sample in range(samples)]
        base=self.root/'completions'/task['id'];base.mkdir(parents=True,exist_ok=True)
        cached={}
        for offset in range(0,len(items),32):
            path=base/f'batch-{offset:05d}.jsonl.gz'
            if path.exists():
                values=read_gzip(path)
                if [(x['index'],x['sample'],x['seed']) for x in values] != [
                        (x['index'],x['sample'],x['seed']) for x in items[offset:offset+32]]:
                    raise ValueError('Existing task batch differs from frozen evaluation plan')
                cached.update({(x['index'],x['sample']):x for x in values})
        for item in items:
            key=(item['index'],item['sample']);path=base/'responses'/f'{item["index"]:06d}-{item["sample"]:02d}.jsonl.gz'
            if key not in cached and path.exists():
                values=read_gzip(path)
                if len(values)!=1 or any(values[0][k]!=item[k] for k in ['index','sample','seed']):
                    raise ValueError('Per-response checkpoint does not match plan')
                cached[key]=values[0]
        state={'task':task,'rows':rows,'items':items,'values':cached,'base':base,
               'started':time.monotonic(),'tokens':0,'written':set()}
        self.states[task['id']]=state
        for item in items:
            if (item['index'],item['sample']) not in cached:
                self.ready.append({**item,'row':rows[item['index']],'task_id':task['id']})
        self.flush(state)

    def flush(self, state):
        task=state['task'];items=state['items'];values=state['values']
        for offset in range(0,len(items),32):
            if offset in state['written']:continue
            batch=items[offset:offset+32]
            if all((x['index'],x['sample']) in values for x in batch):
                write_gzip(state['base']/f'batch-{offset:05d}.jsonl.gz',
                           [values[x['index'],x['sample']] for x in batch])
                state['written'].add(offset)
                for item in batch:
                    path=state['base']/'responses'/f'{item["index"]:06d}-{item["sample"]:02d}.jsonl.gz'
                    path.unlink(missing_ok=True)
        if len(values)!=len(items):return
        info={'task':task,'responses':len(items),'new_generated_tokens':state['tokens'],
              'all_generated_tokens':sum(x['completion_tokens'] for x in values.values()),
              'initialization_seconds':0.,'generation_seconds':time.monotonic()-state['started'],
              'task_seconds':time.monotonic()-state['started'],'pilot':False,
              'response_cap':self.generator.manifest['families'][task['family']]['response_cap'],
              'scheduler':'rolling','request_pool':self.pool_size,
              'actual_draft_method':getattr(self.generator,'active_draft_method','ngram' if task['family']!='qwen4b' else 'eagle3'),
              'draft_methods_present':sorted({value.get('draft_method','unknown') for value in values.values()}),
              'timing_note':'Overlapping task elapsed times; use rolling_sessions for aggregate throughput.'}
        (state['base']/'generation.json').write_text(json.dumps(info,indent=2)+'\n')
        queue.finish(task,'generated',root=self.root)
        print('rolling completed',task['policy'],task['benchmark'],task['id'],flush=True)
        del self.states[task['id']]

    def run(self, first):
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind
        from vllm.lora.request import LoRARequest
        self.first=first;cfg=self.generator.manifest['families'][first['family']]
        policy=self.generator.manifest['policies'][first['policy']]
        initialization=self.generator.activate(first['family'])
        llm=self.generator.engine
        if llm.reset_prefix_cache(reset_running_requests=True) is False:
            raise RuntimeError('Cannot clear prefix cache before adapter switch')
        self.generator.adapter_id+=1
        adapter=LoRARequest(first['policy'],self.generator.adapter_id,policy['adapter']) if policy['adapter'] else None
        began=time.monotonic();tokens=0;claimed=0
        self.add_task(first)
        def take():
            nonlocal claimed
            if not self.ready:
                if claimed>=15 or time.monotonic()-began>3600 or (self.root/'STOP').exists():
                    return None
                task=queue.claim_same_policy(self.owner,first['policy'],root=self.root)
                while task is not None:
                    claimed+=1;self.add_task(task)
                    if self.ready:break
                    task=queue.claim_same_policy(self.owner,first['policy'],root=self.root)
            return self.ready.popleft() if self.ready else None
        def params(item):
            manifest=self.generator.manifest
            return SamplingParams(temperature=manifest['temperature'],top_p=manifest['top_p'],
                    top_k=cfg['top_k'],max_tokens=cfg['response_cap'],seed=item['seed'],
                    ignore_eos=True,stop_token_ids=cfg['stop_token_ids'],include_stop_str_in_output=True,
                    detokenize=False,output_kind=RequestOutputKind.FINAL_ONLY)
        def completed(item,output):
            nonlocal tokens
            state=self.states[item['task_id']];task=state['task'];result=output.outputs[0]
            generated=list(result.token_ids)
            if list(output.prompt_token_ids)!=item['row']['prompt_ids'] or not 0<len(generated)<=cfg['response_cap']:
                raise ValueError('Invalid generated response')
            value={k:item[k] for k in ['index','sample','seed']}
            value.update(policy=task['policy'],benchmark=task['benchmark'],question_id=item['row']['question_id'],
                         tokens=generated,completion=self.generator.tokenizer.decode(generated,skip_special_tokens=True),
                         finish_reason=result.finish_reason,completion_tokens=len(generated),
                         draft_method=getattr(self.generator,'active_draft_method',cfg['speculative_config']['method']))
            path=state['base']/'responses'/f'{item["index"]:06d}-{item["sample"]:02d}.jsonl.gz'
            write_gzip(path,[value])
            state['values'][item['index'],item['sample']]=value
            state['tokens']+=len(generated);tokens+=len(generated)
            self.flush(state)
        try:
            result=drive(llm.llm_engine,take,params,completed,self.pool_size,adapter)
            if self.states:raise RuntimeError('Rolling pool ended with incomplete tasks')
            seconds=time.monotonic()-began
            directory=self.root/'rolling_sessions';directory.mkdir(exist_ok=True)
            (directory/f'{self.owner}-{int(time.time())}.json').write_text(json.dumps({
                'policy':first['policy'],'generated_tokens':tokens,'generation_seconds':seconds,
                'tokens_per_second':tokens/max(seconds,1),'initialization_seconds':initialization,
                'additional_tasks_claimed':claimed,'request_pool':self.pool_size,**result},indent=2)+'\n')
        finally:
            if llm.llm_engine.has_unfinished_requests():
                # Restart resumes per-response checkpoints, including incomplete 32-response batches.
                llm.llm_engine.abort_request(list(llm.llm_engine.output_processor.external_req_ids))
            llm.reset_prefix_cache(reset_running_requests=True)
            if adapter is not None:llm.llm_engine.remove_lora(self.generator.adapter_id)
