"""Portable generation and aggregation for the frozen PBS pass@8 experiment."""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
import os
from pathlib import Path
import tarfile
import time

DEFAULT_REPO = 'tanmayambadkar/MLC-PPO-GURU-checkpoints-2026-12-15'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_release(repo, revision, root, policy=None, all_adapters=False):
    """Download only this policy plus frozen inputs, from a pinned Hub commit."""
    from huggingface_hub import hf_hub_download, snapshot_download
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = hf_hub_download(repo, 'manifest.json', revision=revision)
    manifest = json.loads(Path(manifest_path).read_text())
    archive = hf_hub_download(repo, 'evaluation_inputs.tar.gz', revision=revision)
    if sha256(archive) != manifest['input_archive_sha256']:
        raise ValueError('Frozen evaluation input archive checksum mismatch')
    marker = root / 'inputs.sha256'
    if not marker.exists() or marker.read_text() != manifest['input_archive_sha256']:
        with tarfile.open(archive, 'r:gz') as handle:
            for member in handle.getmembers():
                target = (root / member.name).resolve()
                if not target.is_relative_to(root.resolve()) or not member.isfile():
                    raise ValueError('Unsafe archive member')
            handle.extractall(root, filter='data')
        marker.write_text(manifest['input_archive_sha256'])
    patterns = ['adapters/**'] if all_adapters else []
    if policy and manifest['policies'][policy]['adapter']:
        patterns.append(manifest['policies'][policy]['adapter'] + '/**')
    if patterns:
        snapshot = snapshot_download(repo, revision=revision, allow_patterns=patterns)
        for name, settings in manifest['policies'].items():
            if not settings['adapter'] or not (all_adapters or name == policy):
                continue
            directory = Path(snapshot) / settings['adapter']
            for filename, expected in manifest['adapter_sha256'][name].items():
                if sha256(directory / filename) != expected:
                    raise ValueError(f'Adapter checksum mismatch: {name}/{filename}')
            settings['adapter'] = str(directory)
    (root / 'manifest.resolved.json').write_text(json.dumps(manifest, indent=2))
    return manifest


def read_records(path):
    with gzip.open(path, 'rt') as handle:
        return [json.loads(line) for line in handle]


def write_records(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with gzip.open(temporary, 'wt', compresslevel=1) as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    temporary.replace(path)


def request_plan(rows, samples, family, benchmark, seed):
    from guru_passk.io import sample_seed
    return [(row, sample, sample_seed(family, benchmark, row['index'], sample, seed))
            for row in rows for sample in range(samples)]


def generate(repo, revision, root, policy, benchmark, shard, shards,
             max_num_seqs=128, batch_size=256, merge=False):
    """One GPU per invocation. Statistical protocol is fixed; batching is tunable."""
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    manifest = load_release(repo, revision, root, policy=policy)
    settings = manifest['policies'][policy]
    family = settings['family']
    cfg = manifest['families'][family]
    directory = Path(root) / 'results' / policy / benchmark / f'shard-{shard:03d}-of-{shards:03d}'
    directory.mkdir(parents=True, exist_ok=True)
    identity = {'repo': repo, 'revision': revision, 'policy': policy, 'benchmark': benchmark,
                'shard': shard, 'shards': shards, 'samples': manifest['samples'], 'merge': merge}
    identity_path = directory / 'identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError('Cached shard belongs to a different protocol')
    identity_path.write_text(json.dumps(identity, indent=2))
    rows = [json.loads(line) for line in
            (Path(root) / 'prepared' / family / (benchmark + '.jsonl')).open()]
    rows = rows[shard::shards]
    items = request_plan(rows, manifest['samples'], family, benchmark, manifest['seed'])
    # A completed shard needs no GPU model reload when an orchestration run resumes.
    if (directory / 'generation.json').exists():
        complete = True
        for offset in range(0, len(items), batch_size):
            path = directory / f'batch-{offset:06d}.jsonl.gz'
            if not path.exists():
                complete = False
                break
            expected = [(row['index'], sample, seed)
                        for row, sample, seed in items[offset:offset + batch_size]]
            if [(x['index'], x['sample'], x['seed']) for x in read_records(path)] != expected:
                raise ValueError('Cached shard response identities differ')
        if complete:
            return str(directory)
    tokenizer = AutoTokenizer.from_pretrained(cfg['model'], revision=cfg['revision'])
    model = cfg['model']
    adapter = settings['adapter']
    if merge and adapter:
        # Optional speed experiment. Merging changes numerical execution; label it.
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM
        merged_path = Path(root) / 'merged' / policy
        if not (merged_path / 'config.json').exists():
            backbone = AutoModelForCausalLM.from_pretrained(
                model, revision=cfg['revision'], torch_dtype=torch.bfloat16)
            merged = PeftModel.from_pretrained(backbone, adapter).merge_and_unload()
            merged.save_pretrained(merged_path, safe_serialization=True)
            del backbone, merged
        model = str(merged_path)
        adapter = None
    speculative = copy.deepcopy(cfg['speculative_config'])
    if speculative['method'] == 'eagle3':
        spec = manifest['draft_models'][family]
        speculative['model'] = snapshot_download(spec['model'], revision=spec['revision'])
    kwargs = dict(model=model, dtype='bfloat16', max_model_len=cfg['max_model_len'],
                  max_num_seqs=max_num_seqs, max_num_batched_tokens=8192,
                  gpu_memory_utilization=.90, enable_prefix_caching=True,
                  skip_tokenizer_init=True, seed=manifest['seed'],
                  speculative_config=speculative, disable_log_stats=False)
    if model == cfg['model']:
        kwargs['revision'] = cfg['revision']
    if adapter:
        kwargs.update(enable_lora=True, max_lora_rank=32, max_loras=1)
    llm = LLM(**kwargs)
    lora = LoRARequest(policy, 1, adapter) if adapter else None
    began = time.monotonic()
    generated_tokens = 0
    for offset in range(0, len(items), batch_size):
        batch = items[offset:offset + batch_size]
        output_path = directory / f'batch-{offset:06d}.jsonl.gz'
        if output_path.exists():
            cached = read_records(output_path)
            expected = [(row['index'], sample, seed) for row, sample, seed in batch]
            actual = [(x['index'], x['sample'], x['seed']) for x in cached]
            if actual != expected:
                raise ValueError('Cached response identities differ')
            continue
        params = [SamplingParams(temperature=manifest['temperature'], top_p=manifest['top_p'],
                  top_k=cfg['top_k'], max_tokens=cfg['response_cap'], seed=seed,
                  ignore_eos=True, stop_token_ids=cfg['stop_token_ids'],
                  include_stop_str_in_output=True, detokenize=False)
                  for _, _, seed in batch]
        outputs = llm.generate([{'prompt_token_ids': row['prompt_ids']} for row, _, _ in batch],
                               params, lora_request=lora, use_tqdm=False)
        if len(outputs) != len(batch):
            raise ValueError('Missing generated responses')
        records = []
        for (row, sample, seed), output in zip(batch, outputs):
            response = output.outputs[0]
            tokens = list(response.token_ids)
            if list(output.prompt_token_ids) != row['prompt_ids']:
                raise ValueError('Prompt changed')
            records.append({'index': row['index'], 'question_id': row['question_id'],
                            'sample': sample, 'seed': seed, 'policy': policy,
                            'benchmark': benchmark, 'completion': tokenizer.decode(tokens, skip_special_tokens=True),
                            'tokens': tokens, 'completion_tokens': len(tokens),
                            'finish_reason': response.finish_reason})
            generated_tokens += len(tokens)
        write_records(output_path, records)
        print(policy, benchmark, 'saved', min(offset + batch_size, len(items)), '/', len(items), flush=True)
    info = dict(identity, generated_tokens_this_invocation=generated_tokens,
                generation_seconds=time.monotonic() - began, max_num_seqs=max_num_seqs,
                batch_size=batch_size, drafting=cfg['speculative_config']['method'])
    info['tokens_per_second'] = generated_tokens / max(info['generation_seconds'], 1)
    (directory / 'generation.json').write_text(json.dumps(info, indent=2))
    llm.llm_engine.engine_core.shutdown()
    return str(directory)


def score_records(records, prepared_rows, verifier):
    """The caller supplies an isolated verifier; failures remain errors, never reward 0."""
    import math
    results = []
    for value in records:
        row = prepared_rows[value['index']]
        text = value['completion']
        if not row['score_full_response'] and '</think>' in text:
            text = text.rsplit('</think>', 1)[-1]
        reward = None
        error = None
        try:
            reward = float(verifier(row['data_source'], text, row['gold'], row['extra_info']))
            if not math.isfinite(reward) or not 0 <= reward <= 1:
                raise ValueError('Invalid verifier reward')
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
            reward = None
        results.append({key: value[key] for key in
                        ['index', 'question_id', 'sample', 'seed', 'completion_tokens', 'finish_reason']} |
                       {'reward': reward, 'error': error})
    return results


def summarize(records, samples):
    from guru_passk.metrics import summarize_question
    groups = {}
    for row in records:
        groups.setdefault(row['index'], []).append(row)
    questions = [{'index': index, **summarize_question(rows, samples)}
                 for index, rows in sorted(groups.items())]
    return {'questions': len(questions), 'responses': len(records),
            'mean_reward': sum(x['average_reward'] for x in questions) / len(questions),
            'pass_at_k': {str(k): sum(x['pass_at_k'][str(k)] for x in questions) / len(questions)
                          for k in [1, 2, 4, 8] if k <= samples},
            'per_question': questions}
