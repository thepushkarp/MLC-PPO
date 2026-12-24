import copy
import unittest

from guru_passk.io import sample_seed
from replication.guru_passk.runner import request_plan, score_records, summarize


class ReplicationTests(unittest.TestCase):
    def test_seed_schedule_is_identical_to_running_pbs_evaluation(self):
        rows = [{'index': 3}, {'index': 11}]
        plan = request_plan(rows, 8, 'qwen4b', 'guru', 20261215)
        self.assertEqual(len(plan), 16)
        self.assertEqual(len({seed for _, _, seed in plan}), 16)
        for row, sample, seed in plan:
            self.assertEqual(seed, sample_seed('qwen4b', 'guru', row['index'], sample, 20261215))

    def test_grading_preserves_full_guru_response_and_external_final_answer(self):
        rows = {0: {'score_full_response': True, 'data_source': 'math__math', 'gold': '42', 'extra_info': {}},
                1: {'score_full_response': False, 'data_source': 'math__math', 'gold': '42', 'extra_info': {}}}
        records = [dict(index=i, question_id=str(i), sample=0, seed=2, completion_tokens=12,
                        finish_reason='stop', completion='reasoning</think>\\boxed{42}') for i in range(2)]
        observed = []
        def verifier(source, text, gold, extra):
            observed.append(text)
            return 1.0
        outcomes = score_records(records, rows, verifier)
        self.assertEqual(observed, ['reasoning</think>\\boxed{42}', '\\boxed{42}'])
        self.assertTrue(all(value['reward'] == 1 and value['error'] is None for value in outcomes))

    def test_verifier_error_is_not_counted_as_incorrect(self):
        row = dict(index=0, question_id='0', sample=0, seed=2, completion_tokens=2,
                   finish_reason='stop', completion='answer')
        prepared = {0: dict(score_full_response=True, data_source='math', gold='42', extra_info={})}
        def verifier(*args):
            raise RuntimeError('unavailable')
        result = score_records([row], prepared, verifier)[0]
        self.assertIsNone(result['reward'])
        self.assertIn('unavailable', result['error'])

    def test_duplicate_or_incomplete_samples_are_rejected(self):
        rows = [dict(index=0, question_id='0', sample=i, seed=i, completion_tokens=2,
                     finish_reason='stop', reward=float(i == 0), error=None) for i in range(8)]
        value = summarize(rows, 8)
        self.assertEqual(value['pass_at_k']['1'], .125)
        self.assertEqual(value['pass_at_k']['8'], 1.)
        with self.assertRaises(ValueError):
            summarize(rows[:-1], 8)
        invalid = copy.deepcopy(rows)
        invalid[-1]['sample'] = 0
        with self.assertRaises(ValueError):
            summarize(invalid, 8)


if __name__ == '__main__':
    unittest.main()
