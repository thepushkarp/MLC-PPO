"""Replicate the current three-family pass@8 suite on Modal; no cloud jobs run on import."""
from pathlib import Path
import json
import os
import subprocess
import sys

import modal

SOURCE = Path(__file__).resolve().parents[2]
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))
from replication.guru_passk.runner import DEFAULT_REPO

app = modal.App('mlcppo-frozen-guru-passk')
volume = modal.Volume.from_name('mlcppo-frozen-guru-passk', create_if_missing=True)
secret = modal.Secret.from_name('huggingface-secret')  # HF_TOKEN with read access.


def add_sources(image):
    for package in ['replication', 'guru_passk']:
        image = image.add_local_dir(str(SOURCE / package), f'/opt/repro/{package}', copy=True,
                                    ignore=['**/__pycache__/**', '**/*.pyc'])
    return image.env({'PYTHONPATH': '/opt/repro', 'HF_HOME': '/vol/hf-cache',
                      'VLLM_WORKER_MULTIPROC_METHOD': 'spawn',
                      'TOKENIZERS_PARALLELISM': 'false', 'NUMBA_NUM_THREADS': '2'})


cpu_image = add_sources(modal.Image.debian_slim(python_version='3.11')
                        .pip_install('huggingface-hub==0.36.2', 'numpy==2.3.5'))
gpu_image = add_sources(modal.Image.from_registry('nvidia/cuda:12.8.1-devel-ubuntu22.04',
                                                add_python='3.11')
                       .apt_install('build-essential', 'git')
                       .pip_install('vllm==0.17.1', 'transformers==4.57.6',
                                    'peft==0.18.1', 'huggingface-hub==0.36.2'))
requirements = (SOURCE / 'replication/guru_passk/verifier_requirements.txt').read_text().splitlines()
verifier_image = (modal.Image.debian_slim(python_version='3.11')
                  .apt_install('util-linux')
                  .pip_install(*requirements)
                  .run_commands("python -m nltk.downloader -d /opt/nltk_data punkt punkt_tab")
                  .add_local_dir(str(SOURCE / 'guru_experiment'), '/opt/guru', copy=True,
                                 ignore=['**/__pycache__/**', '**/*.pyc'])
                  .env({'NLTK_DATA': '/opt/nltk_data', 'OPENBLAS_NUM_THREADS': '1',
                        'OMP_NUM_THREADS': '1'}))


@app.function(image=cpu_image, cpu=2, memory=8192, timeout=3600,
              volumes={'/vol': volume}, secrets=[secret])
def prepare(repo, revision):
    from huggingface_hub import snapshot_download
    from replication.guru_passk.runner import load_release
    volume.reload()
    manifest = load_release(repo, revision, '/vol/release', all_adapters=True)
    for cfg in manifest['families'].values():
        snapshot_download(cfg['model'], revision=cfg['revision'])
    for cfg in manifest['draft_models'].values():
        snapshot_download(cfg['model'], revision=cfg['revision'])
    volume.commit()
    return manifest


@app.function(image=gpu_image, gpu='B200', cpu=4, memory=32768, timeout=24 * 3600,
              max_containers=8, volumes={'/vol': volume}, secrets=[secret])
def generate_shard(repo, revision, policy, benchmark, shard, shards,
                   max_num_seqs, batch_size, merge):
    from replication.guru_passk.runner import generate
    volume.reload()
    directory = generate(repo, revision, '/vol/release', policy, benchmark, shard, shards,
                         max_num_seqs=max_num_seqs, batch_size=batch_size, merge=merge)
    volume.commit()
    return directory


@app.function(image=verifier_image, cpu=2, memory=16384, timeout=3600,
              block_network=True, max_containers=16)
def grade_chunk(records, prepared_rows):
    """Generated code executes only in a network-blocked Modal gVisor container."""
    sys.path.insert(0, '/opt/repro')
    # This image intentionally receives no Hub token and mounts no model volume.
    def verifier(data_source, text, gold, extra_info):
        request = {'data_source': data_source, 'solution': text,
                   'ground_truth': gold, 'extra_info': extra_info}
        env = dict(os.environ, PYTHONPATH='/opt/guru/vendor', CODER1_EXEC='unsafe_local')
        process = subprocess.run(['prlimit', '--as=12884901888', '--cpu=40',
                                  '--fsize=67108864', '--nofile=256', '--core=0', '--',
                                  sys.executable, '/opt/guru/verifier_worker.py'],
                                 input=json.dumps(request), capture_output=True, text=True,
                                 timeout=45, env=env)
        if process.returncode:
            raise RuntimeError(f'Verifier failed: {process.stderr[-800:]}')
        return json.loads(process.stdout.strip().splitlines()[-1])['score']
    # Source is copied rather than installing a different reward implementation.
    import math
    results = []
    rows = {int(key): value for key, value in prepared_rows.items()}
    for value in records:
        row = rows[value['index']]
        text = value['completion']
        if not row['score_full_response'] and '</think>' in text:
            text = text.rsplit('</think>', 1)[-1]
        reward = None
        error = None
        for _ in range(2):
            try:
                reward = float(verifier(row['data_source'], text, row['gold'], row['extra_info']))
                if not math.isfinite(reward) or not 0 <= reward <= 1:
                    raise ValueError('Invalid reward')
                error = None
                break
            except Exception as exc:
                reward = None
                error = f'{type(exc).__name__}: {exc}'
        results.append({key: value[key] for key in
                        ['index', 'question_id', 'sample', 'seed', 'completion_tokens', 'finish_reason']} |
                       {'reward': reward, 'error': error})
    return results


@app.function(image=cpu_image, cpu=2, memory=8192, timeout=24 * 3600,
              volumes={'/vol': volume}, secrets=[secret])
def run_suite(repo, revision, policies, benchmarks, shards, max_num_seqs, batch_size, merge):
    from replication.guru_passk.runner import read_records, write_records, summarize
    from huggingface_hub import hf_hub_download
    manifest = prepare.remote(repo, revision)
    selected = policies or list(manifest['policies'])
    benches = benchmarks or manifest['benchmarks']
    if set(selected) - set(manifest['policies']) or set(benches) - set(manifest['benchmarks']):
        raise ValueError('Unknown checkpoint or benchmark')
    handles = []
    for policy in selected:
        for benchmark in benches:
            for shard in range(shards):
                handles.append((policy, benchmark, generate_shard.spawn(
                    repo, revision, policy, benchmark, shard, shards,
                    max_num_seqs, batch_size, merge)))
    # Generation runs in parallel; launch CPU grading as each submitted shard returns.
    grading = []
    for policy, benchmark, handle in handles:
        directory = handle.get()
        volume.reload()
        family = manifest['policies'][policy]['family']
        rows = {x['index']: x for x in (json.loads(line) for line in
                Path(f'/vol/release/prepared/{family}/{benchmark}.jsonl').open())}
        for path in sorted(Path(directory).glob('batch-*.jsonl.gz')):
            records = read_records(path)
            relevant = {x['index']: rows[x['index']] for x in records}
            for start in range(0, len(records), 16):
                grading.append((policy, benchmark, grade_chunk.spawn(records[start:start + 16], relevant)))
    groups = {}
    for policy, benchmark, handle in grading:
        groups.setdefault((policy, benchmark), []).extend(handle.get())
    summaries = []
    for (policy, benchmark), outcomes in groups.items():
        errors = sum(row['error'] is not None for row in outcomes)
        path = Path(f'/vol/release/scored/{policy}/{benchmark}.jsonl.gz')
        write_records(path, outcomes)
        expected = manifest['expected_questions'][manifest['policies'][policy]['family'] + ':' + benchmark]
        if len(outcomes) != expected * manifest['samples']:
            raise ValueError('Incomplete benchmark; refusing to report it as complete')
        result = {'policy': policy, 'benchmark': benchmark, 'verifier_errors': errors,
                  'repo': repo, 'revision': revision, 'merge': merge}
        if not errors:
            result.update(summarize(outcomes, manifest['samples']))
        summaries.append(result)
        path.with_suffix('.summary.json').write_text(json.dumps(result, indent=2))
        volume.commit()
    Path('/vol/release/summary.json').write_text(json.dumps(summaries, indent=2))
    volume.commit()
    return summaries


@app.local_entrypoint()
def main(revision: str, repo: str = DEFAULT_REPO, policies: str = '', benchmarks: str = '',
         shards: int = 8, max_num_seqs: int = 128, batch_size: int = 256, merge: bool = False):
    """Use --detach. Costs accrue only after the user invokes this command."""
    if shards < 1 or max_num_seqs < 1 or batch_size < 1:
        raise ValueError('Shard and batch sizes must be positive')
    result = run_suite.remote(repo, revision, policies.split(',') if policies else [],
                              benchmarks.split(',') if benchmarks else [], shards,
                              max_num_seqs, batch_size, merge)
    print(json.dumps([{key: value for key, value in row.items() if key != 'per_question'}
                      for row in result], indent=2))
