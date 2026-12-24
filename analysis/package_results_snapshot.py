"""Package aggregate results, source summaries and training measurements for GitHub.

No checkpoints, optimizer states, datasets or generated completions are copied.
"""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import shutil

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source-root', type=Path, required=True)
parser.add_argument('--snapshot', type=Path, required=True)
parser.add_argument('--repository', type=Path, required=True)
args = parser.parse_args()
root = args.source_root.resolve()
snapshot = args.snapshot.resolve()
repository = args.repository.resolve()
destination = repository / 'results' / snapshot.name
destination.mkdir(parents=True, exist_ok=True)
for source in snapshot.iterdir():
    if source.is_file() and source.suffix in {'.json', '.csv', '.xlsx'}:
        shutil.copy2(source, destination / source.name)

def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))

inventory = read_csv(snapshot / 'source_inventory.csv')
diagnostics = json.loads((snapshot / 'offline_diagnostics.json').read_text())
training = read_csv(snapshot / 'training_measurements.csv')
paths = {item['source'] for item in inventory if item['recognized'] == 'True'}
paths.update(diagnostics)
for item in training:
    directory = root / item['run_directory']
    for name in ['run_config.json', 'resume_meta.json', 'metrics.jsonl', 'milestones.json', 'budget_extensions.jsonl']:
        if (directory / name).is_file():
            paths.add(str((directory / name).relative_to(root)))

checksums = []
for relative in sorted(paths):
    source = root / relative
    if source.suffix not in {'.json', '.jsonl'} or not source.is_file():
        raise ValueError(f'Unexpected evidence source: {relative}')
    content = source.read_bytes()
    # Parse every record before publication to catch truncated/incomplete files.
    if source.suffix == '.json':
        json.loads(content)
    else:
        for line in content.splitlines():
            if line.strip():
                json.loads(line)
    target = destination / 'evidence' / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    checksums.append({'path': 'evidence/' + relative, 'bytes': len(content),
                      'sha256': hashlib.sha256(content).hexdigest()})
(destination / 'evidence_manifest.json').write_text(json.dumps(checksums, indent=2) + '\n')

rows = read_csv(snapshot / 'latest_completed_evaluations.csv')
all_rows = read_csv(snapshot / 'all_evaluations.csv')
groups = collections.defaultdict(list)
for row in rows:
    if row['benchmark'].startswith('guru_'):
        continue  # Per-domain measurements remain in the CSV/workbook.
    groups[(row['cohort'], row['protocol'], row['response_cap'], row['metric'])].append(row)
lines = ['# Latest completed evaluation tables', '',
         'All values are percentages. Each table holds model, source dataset, decoding protocol, response cap and metric fixed. ',
         'Rows retain their checkpoint milestone and training seed; latest means latest completed, not best score. ',
         'Follow any score link to its saved source summary. Per-domain GURU scores and every earlier milestone are in the CSV and workbook.', '']
for (cohort, protocol, cap, metric), values in sorted(groups.items()):
    lines += [f'## {cohort}: {protocol or "not recorded"}, cap {cap or "not recorded"}, {metric}', '',
              f'Model: `{values[0]["model"]}`. Training data: {values[0]["training_dataset"]}.', '']
    benchmarks = sorted({row['benchmark'] for row in values})
    lines += ['| Method | Seed | Checkpoint | ' + ' | '.join(benchmarks) + ' |',
              '|---|---|---|' + '---:|' * len(benchmarks)]
    cells = collections.defaultdict(dict)
    for row in values:
        key = (row['method_label'], row['training_seed'] or '—', row['milestone'])
        cells[key][row['benchmark']] = row
    for (method, seed, milestone), scores in sorted(cells.items()):
        formatted = []
        for benchmark in benchmarks:
            row = scores.get(benchmark)
            formatted.append(f'[{float(row["percent"]):.2f}](evidence/{row["source"]})' if row else '—')
        lines.append('| ' + ' | '.join([method, seed, milestone] + formatted) + ' |')
    lines.append('')
(destination / 'TABLES.md').write_text('\n'.join(line.rstrip() for line in lines).rstrip() + '\n')

manifest = json.loads((snapshot / 'manifest.json').read_text())
readme = f'''# Collected results — {snapshot.name.removeprefix('consolidated_')}

Snapshot: {manifest['snapshot']}. This snapshot contains **{len(all_rows):,} evaluation metric rows** across **{manifest['research_cohorts']} experiment settings**, with **{len(rows):,} latest-completed metric rows**. Multiple metrics for a benchmark are separate rows; these counts are not numbers of independent experiments.

## Files

- [Readable tables](TABLES.md): latest completed scores, linked to source summaries.
- [Excel workbook](all_results.xlsx): all milestones, individual experiment sheets, source inventory, offline studies and training measurements.
- [Every evaluation measurement](all_evaluations.csv) and [latest completed measurements](latest_completed_evaluations.csv).
- [Offline critic studies and audits](offline_diagnostics.json).
- [Training measurements](training_measurements.csv): trainer-side memory and logged elapsed times.
- [Evidence checksums](evidence_manifest.json): source summaries, training configurations, metrics and resume metadata.
- [Source inventory](source_inventory.csv): also lists auxiliary reports that are not normalized benchmark scores.

## Interpretation

- Keep greedy and sampled results separate. Caps and sample counts differ across protocols; Qwen3-4B sampled external AIME2025 uses 32 samples per question.
- GURU uses 193 held-out problems in five domains, excluding science. Exact success and fractional verifier reward are distinct metrics.
- Most research comparisons use one training seed. Numerical differences alone do not establish statistical significance.
- Phi separate-critic training stopped around 5M. Missing evaluations are not zeros. Earlier and partial evaluations remain explicitly labeled.
- POISE entries are our matched PCA/ridge adaptation, not a claim of exact official implementation fidelity.
- Older GSM8K value-prediction labels were found problematic. Those results are retained as historical measurements, not clean evidence of mathematical calibration.
- Trainer peak allocation excludes independent vLLM-process allocations. Summed logged segment time is not complete end-to-end GPU-hours.
- Historical experiments vary in prompting, context cap, architecture and training recipe. Do not pool them into one overall algorithm average.

## Rebuilding the aggregate files

Install `openpyxl`, then run from the repository root:

```bash
python analysis/consolidate_all_results.py \\
  --source-root results/{snapshot.name}/evidence \\
  --output-dir ../rebuilt
```

The normalized evaluation measurements can be rebuilt from the included evidence. The rebuilt snapshot timestamp and auxiliary-source inventory may differ. No model weights, optimizer tensors, dataset rows, generated completions, credentials or scheduler logs are included in this package.
'''
(destination / 'README.md').write_text(readme)
print(json.dumps({'destination': str(destination), 'evidence_files': len(checksums),
                  'evidence_bytes': sum(item['bytes'] for item in checksums)}, indent=2))
