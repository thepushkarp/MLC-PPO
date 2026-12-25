"""Recompute all published ranks from aggregate CSVs; no private data required."""
import argparse
import csv
from pathlib import Path
import statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    args = parser.parse_args()
    root = args.results
    current = list(csv.DictReader((root / 'pass_at_k.csv').open()))
    combined = list(csv.DictReader((root / 'greedy_and_pass8_full_results.csv').open()))
    published = {(row['family'], row['method']): row for row in
                 csv.DictReader((root / 'final_average_ranks.csv').open())}
    published_greedy = {(row['cohort'], row['method']): row for row in
                        csv.DictReader((root / 'older_single_pass_average_ranks.csv').open())}
    cohorts = {'qwen4b': 'GURU_Qwen3_4B', 'smollm3': 'GURU_SmolLM3_3B', 'olmo3': 'GURU_OLMo3_7B'}
    assert len(current) == len(combined) == 184 and all(row['complete'] == 'True' for row in current)
    lookup = {(row['family'], row['method'], row['benchmark']): row for row in current}
    greedy = {(row['family'], row['method'], row['benchmark']): row for row in combined}
    assert len(lookup) == 184
    for family in cohorts:
        methods = sorted({row['method'] for row in current if row['family'] == family})
        benchmarks = sorted({row['benchmark'] for row in current if row['family'] == family})
        assert len(benchmarks) == 8
        for method in methods:
            ranks = {metric: [] for metric in ['mean_reward', 'pass_at_1', 'pass_at_8', 'greedy_reward']}
            for benchmark in benchmarks:
                for metric in ranks:
                    if metric == 'greedy_reward':
                        scores = {name: round(float(greedy[family, name, benchmark]['greedy_mean_reward_pct']) / 100, 12)
                                  for name in methods}
                    else:
                        scores = {name: round(float(lookup[family, name, benchmark][metric]), 12) for name in methods}
                    value = scores[method]
                    ranks[metric].append(1 + sum(score > value for score in scores.values()) +
                                         (sum(score == value for score in scores.values()) - 1) / 2)
            for metric in ['mean_reward', 'pass_at_1', 'pass_at_8']:
                calculated = statistics.mean(ranks[metric])
                expected = float(published[family, method]['average_' + metric + '_rank'])
                assert abs(calculated - expected) < 1e-12, (family, method, metric, calculated, expected)
            assert abs(statistics.mean(ranks['greedy_reward']) -
                       float(published_greedy[cohorts[family], method]['average_rank'])) < 1e-12
        print(f'{family}: all {len(methods)} methods match published greedy, sampled-reward, pass@1 and pass@8 ranks')
    print('Validation passed: 184 complete comparisons; 23 methods/model combinations; equal benchmark weights and average tied ranks.')


if __name__ == '__main__':
    main()
