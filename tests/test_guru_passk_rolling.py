import json
from pathlib import Path
import sqlite3
import tempfile
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from guru_passk import queue
from guru_passk.io import sample_seed,write_gzip,read_gzip
from guru_passk.rolling import drive,RollingGenerator
from guru_passk.generate import Generator


class RollingTests(unittest.TestCase):
    def test_refills_before_slow_request_finishes(self):
        class Engine:
            def __init__(self):self.active={};self.clock=0;self.events=[]
            def add_request(self,id,prompt,params,lora_request=None):
                self.active[id]=self.clock+params;self.events.append(('add',id,self.clock))
            def step(self):
                self.clock=min(self.active.values())
                ids=[k for k,v in self.active.items() if v==self.clock]
                for id in ids:del self.active[id]
                return [SimpleNamespace(request_id=id,finished=True) for id in ids]
        engine=Engine();items=iter([{'row':{'prompt_ids':[i]},'duration':v} for i,v in enumerate([1,10,1,1])])
        completed=[]
        drive(engine,lambda:next(items,None),lambda x:x['duration'],lambda x,o:completed.append(o.request_id),2)
        self.assertEqual(completed,['rolling-0','rolling-2','rolling-3','rolling-1'])
        self.assertLess(next(t for _,id,t in engine.events if id=='rolling-3'),10)

    def test_policy_claims_are_unique_and_do_not_mix_adapters(self):
        with tempfile.TemporaryDirectory() as path:
            root=Path(path);queue.initialize([dict(id=str(i),family='f',policy=p,benchmark='b',indices=[i])
                                             for i,p in enumerate(['p','other','p'])],root)
            self.assertEqual(queue.claim_same_policy('worker','p',root)['id'],'0')
            self.assertEqual(queue.claim_same_policy('worker2','p',root)['id'],'2')
            self.assertIsNone(queue.claim_same_policy('worker3','p',root))
            self.assertEqual(queue.claim('generate','worker4',root=root)['policy'],'other')

    def test_legacy_worker_retires_without_losing_current_task(self):
        with tempfile.TemporaryDirectory() as path:
            root=Path(path);queue.initialize([dict(id=str(i),family='f',policy='p',benchmark='b',indices=[i]) for i in range(2)],root)
            current=queue.claim('generate','old',root=root);queue.retire_workers(['old'],root)
            queue.finish(current,'generated',root=root)
            self.assertIsNone(queue.claim('generate','old',root=root))
            self.assertIsNone(queue.claim_same_policy('old','p',root=root))
            db=queue.connection(root)
            db.execute('BEGIN IMMEDIATE')
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute('UPDATE tasks SET status="running",owner="old" WHERE id="1"')
            db.close()
            self.assertEqual(queue.counts(root),{'generated':1,'pending':1})
            self.assertEqual(queue.claim('generate','new',root=root)['id'],'1')

    def test_failure_only_marks_unfinished_owned_tasks(self):
        with tempfile.TemporaryDirectory() as path:
            root=Path(path);queue.initialize([dict(id=str(i),family='f',policy='p',benchmark='b',indices=[i]) for i in range(3)],root)
            first=queue.claim('generate','worker',root=root);queue.finish(first,'generated',root=root)
            queue.claim_same_policy('worker','p',root=root)
            queue.fail_owned_generation('worker','test failure',root=root)
            self.assertEqual(queue.counts(root),{'generated':1,'failed_generation':1,'pending':1})

    def test_response_checkpoints_resume_and_legacy_batches_are_preserved(self):
        with tempfile.TemporaryDirectory() as path:
            root=Path(path);task=dict(id='task',family='f',policy='p',benchmark='b',indices=[0])
            queue.initialize([task],root);claimed=queue.claim('generate','owner',root=root)
            generator=SimpleNamespace(active_draft_method='ngram',manifest={'samples':2,'seed':20261215,'families':{'f':{'response_cap':99}}})
            base=root/'completions/task';value=dict(index=0,sample=0,seed=sample_seed('f','b',0,0,20261215),completion_tokens=4)
            write_gzip(base/'responses/000000-00.jsonl.gz',[value])
            pool=RollingGenerator(generator,'owner',root=root)
            with patch('guru_passk.rolling.prepared',return_value={0:{'prompt_ids':[1]}}):pool.add_task(claimed)
            self.assertEqual(len(pool.ready),1)
            state=pool.states['task'];state['values'][0,1]=dict(value,sample=1,seed=sample_seed('f','b',0,1,20261215))
            pool.flush(state)
            self.assertEqual(len(read_gzip(base/'batch-00000.jsonl.gz')),2)
            self.assertFalse((base/'responses/000000-00.jsonl.gz').exists())
            self.assertEqual(queue.counts(root),{'generated':1})

    def test_validated_backend_override_preserves_the_frozen_manifest(self):
        with tempfile.TemporaryDirectory() as path:
            root=Path(path);(root/'backends.json').write_text(json.dumps({'f':{'drafting':False}}))
            manifest={'seed':7,'families':{'f':dict(model='model',revision='pin',max_num_seqs=8,
                      max_model_len=4096,speculative_config={'method':'ngram','num_speculative_tokens':3})}}
            seen=[]
            fake_llm=lambda **kwargs:seen.append(kwargs) or SimpleNamespace()
            tokenizer=SimpleNamespace(from_pretrained=lambda *a,**k:'tokenizer')
            with patch('guru_passk.generate.ROOT',root),patch.dict(sys.modules,{
                    'vllm':SimpleNamespace(LLM=fake_llm),
                    'transformers':SimpleNamespace(AutoTokenizer=tokenizer)}):
                generator=Generator(manifest)
                generator.activate('f')
                self.assertIsNone(seen[-1]['speculative_config'])
                self.assertEqual(generator.active_draft_method,'none')
                explicit=Generator(manifest,honor_backend_config=False)
                explicit.activate('f')
                self.assertEqual(seen[-1]['speculative_config']['method'],'ngram')
            self.assertEqual(manifest['families']['f']['speculative_config']['method'],'ngram')


if __name__=='__main__':unittest.main()
