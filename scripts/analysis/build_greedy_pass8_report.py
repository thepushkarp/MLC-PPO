"""Join completed historical greedy evaluations with the frozen pass@8 campaign."""
import argparse
import csv
import datetime
import hashlib
import json
from pathlib import Path
import statistics

FAMILIES = {'qwen4b': ('GURU_Qwen3_4B', 'Qwen3-4B'),
            'smollm3': ('GURU_SmolLM3_3B', 'SmolLM3-3B'),
            'olmo3': ('GURU_OLMo3_7B', 'OLMo3-7B')}
BENCHMARKS = ['guru', 'math500', 'aime2024', 'aime2025', 'gpqa_diamond', 'zebra', 'hitab', 'ifeval']
HEADERS = ['GURU', 'MATH-500', 'AIME24', 'AIME25', 'GPQA', 'Zebra', 'HiTab', 'IFEval']
METHODS = {'base': 'Starting model', 'mean': 'Mean MLC-PPO',
           'individual_advantages': 'Independent MLC-PPO', 'final': 'Final-head PPO',
           'full_critic': 'Full-critic PPO', 'grpo': 'GRPO', 'rloo': 'RLOO', 'poise': 'POISE adaptation'}


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--historical', type=Path, required=True)
    parser.add_argument('--campaign', type=Path, default=Path('runs/guru_passk_2026_12_15'))
    args = parser.parse_args()
    current_path = args.campaign / 'reports/pass_at_k.csv'
    historical = list(csv.DictReader(args.historical.open()))
    current = list(csv.DictReader(current_path.open()))
    assert len(current) == 184 and all(x['complete'] == 'True' for x in current)
    lookup = {}
    for row in historical:
        if (row['cohort'] not in {value[0] for value in FAMILIES.values()} or
                row['protocol'] != 'greedy' or row['status'] != 'complete' or
                row['is_latest_completed'] != 'True' or row['benchmark'] not in BENCHMARKS or
                row['metric'] not in ['exact_accuracy', 'mean_reward']):
            continue
        key = (row['cohort'], row['method'], row['benchmark'], row['metric'])
        assert key not in lookup, key
        lookup[key] = row
    rows = []
    for row in current:
        family = row['family']
        cohort, model = FAMILIES[family]
        key = (cohort, row['method'], row['benchmark'])
        exact = lookup[*key, 'exact_accuracy']
        reward = lookup[*key, 'mean_reward']
        assert int(float(exact['questions'])) == int(row['questions_expected'])
        assert int(float(exact['samples_per_question'])) == 1
        assert int(row['samples_per_question']) == 8
        assert int(exact['response_cap']) == (32768 if family == 'olmo3' else 16384)
        rows.append({'family': family, 'model': model, 'method': row['method'],
                     'method_label': METHODS[row['method']], 'benchmark': row['benchmark'],
                     'questions': int(row['questions_completed']),
                     'response_cap': int(exact['response_cap']),
                     'greedy_exact_accuracy_pct': 100 * float(exact['value']),
                     'greedy_mean_reward_pct': 100 * float(reward['value']),
                     **{f'sampled_pass_at_{k}_pct': 100 * float(row[f'pass_at_{k}']) for k in [1, 2, 4, 8]},
                     'sampled_mean_reward_pct': 100 * float(row['mean_reward']),
                     'sampled_average_response_tokens': float(row['average_response_tokens']),
                     'sampled_total_output_tokens': int(row['generated_tokens_scored']),
                     'greedy_source': exact['source'],
                     'sampled_checkpoint_step': int(row['checkpoint_step']),
                     'sampled_training_tokens': int(row['training_tokens'])})
    by_key = {(row['family'], row['method'], row['benchmark']): row for row in rows}
    assert len(by_key) == len(rows) == 184
    ranking = []
    for family in FAMILIES:
        methods = [method for method in METHODS if (family, method, 'guru') in by_key]
        for method in methods:
            result = {'family': family, 'method': method, 'benchmarks': 8, 'methods_compared': len(methods)}
            for metric in ['greedy_exact_accuracy_pct', 'greedy_mean_reward_pct',
                           'sampled_mean_reward_pct', 'sampled_pass_at_1_pct', 'sampled_pass_at_8_pct']:
                ranks = []
                for benchmark in BENCHMARKS:
                    scores = {name: round(by_key[family, name, benchmark][metric], 10) for name in methods}
                    value = scores[method]
                    ranks.append(1 + sum(x > value for x in scores.values()) +
                                 (sum(x == value for x in scores.values()) - 1) / 2)
                result[metric.removesuffix('_pct') + '_average_rank'] = statistics.mean(ranks)
            ranking.append(result)
    out = args.campaign / 'reports'
    write_csv(out / 'greedy_and_pass8_full_results.csv', rows)
    write_csv(out / 'greedy_and_pass8_average_ranks.csv', ranking)
    notes = [
        'Each displayed pair is greedy exact accuracy / sampled pass@8, in percent.',
        'Greedy is one response at temperature 0. Sampling uses eight responses at temperature 0.6, top-p 0.95; Qwen top-k 20, others unrestricted.',
        'Completion caps: Qwen and SmolLM3 16,384 tokens; OLMo 32,768 tokens.',
        'Greedy and sampled evaluations use the same starting models and retained final GURU-trained checkpoints, approximately 10M generated training tokens, one training seed.',
        'GURU excludes science (193 questions). Other counts: MATH-500 500, AIME24 30, AIME25 30, GPQA 198, Zebra 200, HiTab 1000, IFEval 541.',
        'Exact accuracy and pass@8 require reward exactly 1. Partial-credit mean reward is preserved separately; prior reward-rank tables use that score.',
        'Pass@8 is success in at least one of eight sampled attempts; its inference budget is larger than greedy.',
        'Ranks are within model family, equally weighted across eight benchmarks, with average tied ranks.',
        'OLMo has no full-critic checkpoint. POISE denotes the matched local adaptation.',
        'No statistical significance is implied by the displayed score or rank differences.'
    ]
    lines = ['# Complete greedy and pass@8 evaluations', '', *[f'- {note}' for note in notes], '']
    for family, (_, model) in FAMILIES.items():
        lines.extend(['## ' + model, '', '| Method | ' + ' | '.join(HEADERS) + ' |',
                      '|---|' + '---:|' * len(BENCHMARKS)])
        for method, label in METHODS.items():
            if (family, method, 'guru') not in by_key:
                continue
            cells = []
            for benchmark in BENCHMARKS:
                value = by_key[family, method, benchmark]
                cells.append(f'{value["greedy_exact_accuracy_pct"]:.1f} / {value["sampled_pass_at_8_pct"]:.1f}')
            lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
        lines.append('')
    (out / 'greedy_and_pass8_full_results.md').write_text('\n'.join(lines) + '\n')
    provenance = {'created': datetime.datetime.now().astimezone().isoformat(), 'notes': notes,
                  'historical_sha256': hashlib.sha256(args.historical.read_bytes()).hexdigest(),
                  'campaign_csv_sha256': hashlib.sha256(current_path.read_bytes()).hexdigest(),
                  'complete_checkpoint_benchmark_pairs': len(rows)}
    (out / 'greedy_and_pass8_protocol.json').write_text(json.dumps(provenance, indent=2) + '\n')
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = 'Protocol'
    for note in notes:
        sheet.append([note])
    sheet.column_dimensions['A'].width = 115
    for row in sheet:
        row[0].alignment = Alignment(wrap_text=True, vertical='top')
        sheet.row_dimensions[row[0].row].height = 36
    for title, values in [('All metrics', rows), ('Average ranks', ranking)]:
        sheet = workbook.create_sheet(title)
        sheet.append(list(values[0]))
        for value in values:
            sheet.append(list(value.values()))
    for family, (_, model) in FAMILIES.items():
        for label, metric in [('greedy', 'greedy_exact_accuracy_pct'), ('pass8', 'sampled_pass_at_8_pct')]:
            sheet = workbook.create_sheet(f'{family}_{label}')
            sheet.append(['Method', *HEADERS])
            for method, display in METHODS.items():
                if (family, method, 'guru') in by_key:
                    sheet.append([display, *[by_key[family, method, benchmark][metric] for benchmark in BENCHMARKS]])
    for sheet in workbook:
        if sheet.title == 'Protocol':
            continue
        sheet.freeze_panes = 'B2'
        sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.fill = PatternFill('solid', fgColor='17365D')
            cell.font = Font(color='FFFFFF', bold=True)
        for row in sheet.iter_rows(min_row=2):
            for cell in row:
                if isinstance(cell.value, float):
                    cell.number_format = '0.00' if sheet.title == 'Average ranks' else '0.0'
        for column in range(1, sheet.max_column + 1):
            sheet.column_dimensions[get_column_letter(column)].width = 26 if column == 1 else 19
    workbook.save(out / 'greedy_and_pass8_full_results.xlsx')
    print(json.dumps({'pairs': len(rows), 'rank_rows': len(ranking), 'workbook_sheets': len(workbook.sheetnames),
                      'output_directory': str(out)}, indent=2))


if __name__ == '__main__':
    main()
