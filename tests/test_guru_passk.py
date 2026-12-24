import json
import tempfile
import threading
from pathlib import Path
import unittest
import os
from unittest.mock import patch
from guru_passk.metrics import pass_at_k,summarize_question
from guru_passk import queue
from guru_passk.io import sample_seed,read_gzip,write_gzip
from guru_passk.generate import normalize_cuda_visibility


class PassKTests(unittest.TestCase):
    def test_pbs_gpu_uuid_is_normalized_before_vllm_initialization(self):
        with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'GPU-assigned'},clear=True), \
             patch('guru_passk.generate.subprocess.check_output',return_value='2, GPU-assigned\n3, GPU-other\n'):
            normalize_cuda_visibility()
            self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'],'2')
            self.assertEqual(os.environ['CUDA_DEVICE_ORDER'],'PCI_BUS_ID')

    def test_passk_is_not_average_accuracy(self):
        self.assertEqual(pass_at_k(8,1,1),.125)
        self.assertEqual(pass_at_k(8,1,8),1.)
        self.assertAlmostEqual(pass_at_k(8,1,4),.5)
        self.assertEqual(pass_at_k(8,0,8),0.)
        self.assertEqual(pass_at_k(8,8,1),1.)

    def test_incomplete_or_failed_verification_is_not_scored(self):
        rows=[dict(sample=i,reward=1.,error=None,finish_reason='stop',completion_tokens=2) for i in range(8)]
        self.assertEqual(summarize_question(rows,8)['pass_at_k']['8'],1.)
        with self.assertRaises(ValueError):summarize_question(rows[:-1],8)
        rows[0]['error']='verifier unavailable'
        with self.assertRaises(ValueError):summarize_question(rows,8)

    def test_seeds_are_stable_and_distinct(self):
        values={sample_seed('family','benchmark',3,i) for i in range(8)}
        self.assertEqual(len(values),8)
        self.assertTrue(all(0<=x<2**63 for x in values))
        self.assertEqual(sample_seed('family','benchmark',3,0),sample_seed('family','benchmark',3,0))

    def test_atomic_generation_records(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'batch.jsonl.gz';rows=[dict(index=0,sample=0,tokens=[1,2],completion='answer')]
            write_gzip(path,rows);self.assertEqual(read_gzip(path),rows)

    def test_concurrent_claims_do_not_duplicate_samples(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            tasks=[dict(id=str(i),family='f',policy='p',benchmark='b',indices=[i]) for i in range(12)]
            queue.initialize(tasks,root);claimed=[]
            def consume(owner):
                while True:
                    task=queue.claim('generate',owner,root=root)
                    if task is None:return
                    claimed.append(task['id'])
            threads=[threading.Thread(target=consume,args=(str(i),)) for i in range(4)]
            for thread in threads:thread.start()
            for thread in threads:thread.join()
            self.assertEqual(len(claimed),12);self.assertEqual(len(set(claimed)),12)


if __name__=='__main__':unittest.main()
