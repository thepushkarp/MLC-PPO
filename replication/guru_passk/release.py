"""Export inference adapters and the exact private evaluation inputs to Hugging Face."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tarfile

from replication.guru_passk.runner import DEFAULT_REPO, sha256

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'runs/guru_passk_2026_12_15'


def link_or_copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha256(source) != sha256(target):
            raise ValueError(f'Existing export changed: {target}')
        return
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def build(destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((RUN / 'manifest.json').read_text())
    shutil.copy2(RUN / 'manifest.json', destination / 'source_manifest.json')
    manifest['draft_models'] = {'qwen4b': {'model': 'AngelSlim/Qwen3-4B_eagle3',
                            'revision': 'fd331e59626c8e95c392381a16ee59d518727fbb'}}
    manifest['adapter_sha256'] = {}
    for policy, settings in manifest['policies'].items():
        if not settings['adapter']:
            continue
        source = Path(settings['adapter'])
        target = destination / 'adapters' / policy
        target.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for filename in ['adapter_config.json', 'adapter_model.safetensors', 'tokenizer.json',
                         'tokenizer_config.json', 'chat_template.jinja',
                         'special_tokens_map.json', 'added_tokens.json']:
            if (source / filename).is_file():
                link_or_copy(source / filename, target / filename)
                hashes[filename] = sha256(target / filename)
        metadata = dict(settings, original_checkpoint=str(source),
                        base_model=manifest['families'][settings['family']]['model'],
                        base_revision=manifest['families'][settings['family']]['revision'])
        (target / 'training_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
        manifest['adapter_sha256'][policy] = hashes
        settings['adapter'] = 'adapters/' + policy
    archive = destination / 'evaluation_inputs.tar.gz'
    with tarfile.open(archive, 'w:gz', compresslevel=6) as handle:
        for family in manifest['families']:
            for benchmark in manifest['benchmarks']:
                source = RUN / 'prepared' / family / (benchmark + '.jsonl')
                handle.add(source, arcname=f'prepared/{family}/{benchmark}.jsonl', recursive=False)
    manifest['input_archive_sha256'] = sha256(archive)
    manifest['notes'] = [note for note in manifest['notes'] if 'Phi' not in note]
    manifest['release_notes'] = [
        'Private research replication bundle; benchmark access and original model licenses still apply.',
        '20 inference adapters and three starting-model controls. Critic transformers and optimizer states excluded.',
        'Frozen inputs include exact prompt token IDs, gold answers, source routing, and per-family chat templates.',
        'Cloud batching and optional merged LoRA may change numerical outputs; seeds do not imply cross-hardware bitwise equality.'
    ]
    (destination / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    for package in ['replication', 'guru_passk']:
        shutil.copytree(ROOT / package, destination / package, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (destination / 'tests').mkdir(exist_ok=True)
    for source in (ROOT / 'tests').glob('test_guru_passk*.py'):
        shutil.copy2(source, destination / 'tests' / source.name)
    # Only the verifier and pinned vendor/reference code are needed from training.
    target = destination / 'guru_experiment'
    target.mkdir(exist_ok=True)
    for filename in ['verifier_worker.py', '__init__.py']:
        source = ROOT / 'guru_experiment' / filename
        if source.exists():
            shutil.copy2(source, target / filename)
    for directory in ['reference', 'vendor']:
        shutil.copytree(ROOT / 'guru_experiment' / directory, target / directory,
                        dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copy2(ROOT / 'replication/guru_passk/README.md', destination / 'REPLICATION.md')
    card = '''---
library_name: peft
tags:
- reinforcement-learning
- rlvr
- lora
- mlc-ppo
---
# GURU-trained MLC-PPO and baseline policy adapters

Private research replication bundle for Qwen3-4B, SmolLM3-3B and OLMo-3-7B-Instruct-DPO.
Contains 20 trained policy adapters, a manifest covering 23 policies including starting controls,
and the exact pass@8 evaluation input snapshots. See REPLICATION.md for commands.

Use each adapter with the base model and revision recorded in manifest.json. These are
inference policy adapters, not resumable training checkpoints. Full critic weights and
optimizer state are deliberately omitted because they are not needed for evaluation.

The bundled benchmark inputs are for authorized research collaborators. Keep this
repository private; access is not a substitute for applicable dataset/model terms.
Never put HF tokens in source, commands shared with collaborators, or commits.
'''
    (destination / 'README.md').write_text(card)
    entries = [f'{sha256(path)}  {path.relative_to(destination)}' for path in sorted(destination.rglob('*'))
               if path.is_file() and path.name != 'CHECKSUMS.sha256']
    (destination / 'CHECKSUMS.sha256').write_text('\n'.join(entries) + '\n')
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--destination', default=str(RUN / 'huggingface_export'))
    parser.add_argument('--repo', default=DEFAULT_REPO)
    parser.add_argument('--upload', action='store_true')
    args = parser.parse_args()
    manifest = build(args.destination)
    total = sum(path.stat().st_size for path in Path(args.destination).rglob('*') if path.is_file())
    print(json.dumps({'policies': len(manifest['policies']),
                      'adapters': len(manifest['adapter_sha256']), 'bytes': total}), flush=True)
    if args.upload:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.repo, private=True, exist_ok=True)
        if not api.model_info(args.repo).private:
            raise RuntimeError('Benchmark bundle must stay private')
        commit = api.upload_folder(repo_id=args.repo, folder_path=args.destination,
                                   commit_message='Release frozen three-family GURU policies and pass@8 replication kit')
        info = api.model_info(args.repo, revision=commit.oid, files_metadata=True)
        siblings = {file.rfilename: file for file in info.siblings}
        for policy, hashes in manifest['adapter_sha256'].items():
            path = f'adapters/{policy}/adapter_model.safetensors'
            remote = siblings[path]
            if remote.lfs is None or remote.lfs.sha256 != hashes['adapter_model.safetensors']:
                raise RuntimeError(f'Remote checkpoint hash mismatch: {policy}')
        result = {'repo': args.repo, 'url': f'https://huggingface.co/{args.repo}',
                  'revision': commit.oid, 'private': True, 'adapters': len(manifest['adapter_sha256']),
                  'remote_adapter_hashes_verified': True, 'bytes': total}
        (RUN / 'huggingface_release.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
