"""Publish aggregate tables and score-only evidence, excluding benchmark text."""
import argparse
import collections
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--historical', type=Path, required=True)
    args = parser.parse_args()
    root, out = args.campaign, args.destination
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root / 'manifest.json').read_text())
    final = json.loads((root / 'final_status.json').read_text())
    assert final['status'] == 'finished' and final['task_counts'] == {'done': 7797}
    reports = root / 'reports'
    names = ['pass_at_k.csv', 'final_average_ranks.csv', 'problem_bootstrap_intervals.json',
             'greedy_and_pass8_full_results.csv', 'greedy_and_pass8_full_results.md',
             'greedy_and_pass8_full_results.xlsx', 'greedy_and_pass8_average_ranks.csv',
             'greedy_and_pass8_protocol.json', 'older_single_pass_average_ranks.csv',
             'older_single_pass_average_ranks.md', 'older_single_pass_per_benchmark_ranks.csv',
             'older_single_pass_rank_protocol.json', 'older_guru_single_pass_tokens.csv',
             'older_guru_greedy_all_methods.csv']
    for name in names:
        shutil.copy2(reports / name, out / name)
    shutil.copy2(root / 'final_status.json', out / 'final_status.json')
    rows = list(csv.DictReader((reports / 'pass_at_k.csv').open()))
    assert len(rows) == 184 and all(row['complete'] == 'True' for row in rows)
    expected = {(manifest['policies'][policy]['family'], manifest['policies'][policy]['method'], benchmark):
                manifest['expected_questions'][manifest['policies'][policy]['family'] + ':' + benchmark]
                for policy in manifest['policies'] for benchmark in manifest['benchmarks']}
    assert len(expected) == 184
    totals = collections.defaultdict(lambda: collections.defaultdict(float))
    seen = set()
    database = sqlite3.connect(f'file:{root / "tasks.sqlite"}?mode=ro', uri=True)
    tasks = database.execute('SELECT id,policy,benchmark FROM tasks WHERE status="done" ORDER BY priority').fetchall()
    sample_fields = ['family', 'method', 'benchmark', 'question_id', 'index', 'sample',
                     'seed', 'reward', 'completion_tokens', 'finish_reason']
    question_fields = ['family', 'method', 'benchmark', 'question_id', 'index', 'samples',
                       'successes', 'mean_reward', 'pass_at_1', 'pass_at_2', 'pass_at_4',
                       'pass_at_8', 'completion_tokens', 'truncated']
    sample_count = 0
    with gzip.open(out / 'sampled_per_response.csv.gz', 'wt', newline='') as samples, \
            gzip.open(out / 'sampled_per_question.csv.gz', 'wt', newline='') as questions:
        sw = csv.DictWriter(samples, fieldnames=sample_fields)
        qw = csv.DictWriter(questions, fieldnames=question_fields)
        sw.writeheader()
        qw.writeheader()
        for task_id, policy, benchmark in tasks:
            settings = manifest['policies'][policy]
            prefix = {'family': settings['family'], 'method': settings['method'], 'benchmark': benchmark}
            summary = json.loads((root / 'task_summaries' / (task_id + '.json')).read_text())
            assert summary['errors'] == 0
            key = (settings['family'], settings['method'], benchmark)
            outcomes = collections.defaultdict(list)
            with gzip.open(root / 'scored' / (task_id + '.jsonl.gz'), 'rt') as handle:
                for line in handle:
                    value = json.loads(line)
                    assert value['error'] is None and value['reward'] is not None
                    sw.writerow(prefix | {name: value[name] for name in sample_fields if name not in prefix})
                    outcomes[value['index']].append(value)
                    sample_count += 1
            for value in summary['questions']:
                identity = (*key, value['index'])
                assert identity not in seen
                seen.add(identity)
                observed = outcomes[value['index']]
                assert len(observed) == 8 and {item['sample'] for item in observed} == set(range(8))
                assert sum(item['reward'] == 1 for item in observed) == value['successes']
                assert abs(sum(item['reward'] for item in observed) / 8 - value['average_reward']) < 1e-12
                qw.writerow(prefix | {name: value[name] for name in
                            ['question_id', 'index', 'samples', 'successes', 'completion_tokens', 'truncated']} |
                            {'mean_reward': value['average_reward']} |
                            {f'pass_at_{k}': value['pass_at_k'][str(k)] for k in [1, 2, 4, 8]})
                totals[key]['questions'] += 1
                totals[key]['mean_reward'] += value['average_reward']
                for k in [1, 2, 4, 8]:
                    totals[key][f'pass_at_{k}'] += value['pass_at_k'][str(k)]
    assert sample_count == 495328 and len(seen) == 61916
    for row in rows:
        key = (row['family'], row['method'], row['benchmark'])
        n = totals[key]['questions']
        assert n == expected[key] == int(row['questions_completed'])
        for metric in ['mean_reward', 'pass_at_1', 'pass_at_2', 'pass_at_4', 'pass_at_8']:
            assert abs(totals[key][metric] / n - float(row[metric])) < 1e-12, (key, metric)
    historical = list(csv.DictReader(args.historical.open()))
    cohort_family = {'GURU_Qwen3_4B': 'qwen4b', 'GURU_SmolLM3_3B': 'smollm3', 'GURU_OLMo3_7B': 'olmo3'}
    greedy = [row for row in historical if row['cohort'] in cohort_family and row['protocol'] == 'greedy'
              and row['status'] == 'complete' and row['is_latest_completed'] == 'True'
              and row['metric'] == 'exact_accuracy' and row['benchmark'] in manifest['benchmarks']]
    assert len(greedy) == 184
    current = {(row['family'], row['method'], row['benchmark']): row for row in rows}
    cache = {}
    greedy_count = 0
    workspace = root.resolve().parents[1]
    fields = ['family', 'method', 'benchmark', 'question_id', 'index', 'reward',
              'exact_success', 'completion_tokens', 'finish_reason']
    with gzip.open(out / 'greedy_per_question.csv.gz', 'wt', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in greedy:
            family = cohort_family[row['cohort']]
            key = (family, row['method'], row['benchmark'])
            assert int(row['checkpoint_step']) == int(current[key]['checkpoint_step'])
            folder = workspace / Path(row['source']).parent
            path = folder / ('results.jsonl' if row['benchmark'] == 'guru' else 'predictions.jsonl')
            if path not in cache:
                # Retain scalar outcome fields only; never export prompts, golds or completions.
                values = []
                with path.open() as source:
                    for index, line in enumerate(source):
                        value = json.loads(line)
                        values.append({'index': value.get('index', index), 'id': value.get('id'),
                                       **{k: value.get(k) for k in ['benchmark', 'reward', 'error',
                                            'completion_tokens', 'finish_reason']}})
                cache[path] = values
            values = cache[path] if row['benchmark'] == 'guru' else [value for value in cache[path]
                                                                              if value['benchmark'] == row['benchmark']]
            assert len(values) == expected[key]
            assert all(value['error'] is None and value['reward'] is not None for value in values)
            assert abs(sum(value['reward'] == 1 for value in values) / len(values) - float(row['value'])) < 1e-12
            for value in values:
                writer.writerow({'family': family, 'method': row['method'], 'benchmark': row['benchmark'],
                                 'question_id': value['id'] if row['benchmark'] == 'guru'
                                 else row['benchmark'] + ':' + str(value['index']),
                                 **{k: value[k] for k in ['index', 'reward', 'completion_tokens', 'finish_reason']},
                                 'exact_success': int(value['reward'] == 1)})
                greedy_count += 1
    assert greedy_count == 61916
    release = json.loads((root / 'huggingface_release.json').read_text())
    provenance = {'campaign_completed': final['timestamp'], 'families': {}, 'policies': {},
                  'evaluation_seed': manifest['seed'], 'temperature': manifest['temperature'],
                  'top_p': manifest['top_p'], 'samples_per_question': 8,
                  'benchmarks': manifest['benchmarks'], 'expected_questions': manifest['expected_questions'],
                  'checkpoint_repository': release['url'], 'checkpoint_repository_revision': release['revision']}
    adapter_manifest = json.loads((root / 'huggingface_export/manifest.json').read_text())
    for family, cfg in manifest['families'].items():
        provenance['families'][family] = {key: cfg[key] for key in
                ['model', 'revision', 'response_cap', 'top_k', 'stop_token_ids', 'chat_template_sha256']}
    for name, cfg in manifest['policies'].items():
        provenance['policies'][name] = {key: cfg[key] for key in
                ['family', 'method', 'checkpoint_step', 'training_tokens']}
        provenance['policies'][name]['adapter_weights_sha256'] = adapter_manifest['adapter_sha256'].get(name, {}).get('adapter_model.safetensors')
    (out / 'model_and_protocol_manifest.json').write_text(json.dumps(provenance, indent=2) + '\n')
    shutil.copy2(root / 'backends.json', out / 'selected_generation_backends.json')
    validation = {'status': 'passed', 'complete_checkpoint_benchmark_pairs': 184,
                  'sampled_responses': sample_count, 'sampled_question_checkpoint_pairs': len(seen),
                  'greedy_question_checkpoint_pairs': greedy_count,
                  'sampled_aggregate_scores_recomputed_from_outcomes': True,
                  'greedy_exact_scores_recomputed_from_outcomes': True,
                  'greedy_and_sampled_checkpoint_steps_match': True,
                  'published_record_fields_exclude_prompts_golds_and_generated_text': True}
    (out / 'validation.json').write_text(json.dumps(validation, indent=2) + '\n')
    print(json.dumps(validation, indent=2), flush=True)


if __name__ == '__main__':
    main()
