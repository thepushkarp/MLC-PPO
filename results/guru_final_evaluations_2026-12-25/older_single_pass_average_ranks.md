# Older single-pass greedy evaluation: average ranks

Equal-weight average rank across GURU, MATH-500, AIME24, AIME25, GPQA Diamond, Zebra, HiTab and IFEval. Lower is better; tied scores share their average rank. Each benchmark is ranked by mean verifier reward (accuracy on binary rewards). Token counts are pooled across all 2,692 responses per checkpoint, including reasoning and truncations. These are historical greedy evaluations, not the ongoing pass@8 run.

## Qwen3-4B

| Method | Average rank ↓ | Average output tokens/response |
|---|---:|---:|
| Mean MLC-PPO | 2.00 | 3,678 |
| Final-head PPO | 3.00 | 3,982 |
| Independent MLC-PPO | 3.38 | 4,355 |
| Full-critic PPO | 4.00 | 4,676 |
| RLOO | 5.00 | 4,289 |
| POISE adaptation | 5.25 | 4,000 |
| GRPO | 6.62 | 4,906 |
| Starting model | 6.75 | 4,837 |

## SmolLM3-3B

| Method | Average rank ↓ | Average output tokens/response |
|---|---:|---:|
| Independent MLC-PPO | 1.81 | 5,856 |
| Mean MLC-PPO | 3.31 | 6,613 |
| RLOO | 4.44 | 6,723 |
| POISE adaptation | 4.50 | 6,028 |
| Final-head PPO | 4.94 | 6,922 |
| GRPO | 5.50 | 6,468 |
| Starting model | 5.69 | 6,921 |
| Full-critic PPO | 5.81 | 7,749 |

## OLMo3-7B

| Method | Average rank ↓ | Average output tokens/response |
|---|---:|---:|
| Independent MLC-PPO | 2.25 | 2,640 |
| POISE adaptation | 2.31 | 2,331 |
| Final-head PPO | 3.81 | 2,787 |
| Mean MLC-PPO | 4.31 | 2,338 |
| RLOO | 4.50 | 2,870 |
| GRPO | 5.12 | 2,472 |
| Starting model | 5.69 | 2,065 |

OLMo has seven evaluated methods; the other models have eight. Full-critic PPO was not run on OLMo. Ranks compare methods within a model, not across model families. Rank differences alone do not establish statistical significance. Raw per-benchmark scores/ranks are retained in older_single_pass_per_benchmark_ranks.csv.
