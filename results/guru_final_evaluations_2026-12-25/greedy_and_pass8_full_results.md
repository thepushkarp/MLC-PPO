# Complete greedy and pass@8 evaluations

- Each displayed pair is greedy exact accuracy / sampled pass@8, in percent.
- Greedy is one response at temperature 0. Sampling uses eight responses at temperature 0.6, top-p 0.95; Qwen top-k 20, others unrestricted.
- Completion caps: Qwen and SmolLM3 16,384 tokens; OLMo 32,768 tokens.
- Greedy and sampled evaluations use the same starting models and retained final GURU-trained checkpoints, approximately 10M generated training tokens, one training seed.
- GURU excludes science (193 questions). Other counts: MATH-500 500, AIME24 30, AIME25 30, GPQA 198, Zebra 200, HiTab 1000, IFEval 541.
- Exact accuracy and pass@8 require reward exactly 1. Partial-credit mean reward is preserved separately; prior reward-rank tables use that score.
- Pass@8 is success in at least one of eight sampled attempts; its inference budget is larger than greedy.
- Ranks are within model family, equally weighted across eight benchmarks, with average tied ranks.
- OLMo has no full-critic checkpoint. POISE denotes the matched local adaptation.
- No statistical significance is implied by the displayed score or rank differences.

## Qwen3-4B

| Method | GURU | MATH-500 | AIME24 | AIME25 | GPQA | Zebra | HiTab | IFEval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Starting model | 59.1 / 87.0 | 90.4 / 95.6 | 53.3 / 80.0 | 46.7 / 66.7 | 48.5 / 76.8 | 6.5 / 21.5 | 63.8 / 78.8 | 81.1 / 90.6 |
| Mean MLC-PPO | 73.1 / 90.2 | 93.0 / 96.2 | 56.7 / 80.0 | 50.0 / 73.3 | 57.6 / 75.8 | 10.5 / 21.5 | 69.4 / 79.0 | 81.1 / 89.8 |
| Independent MLC-PPO | 69.4 / 89.6 | 92.2 / 96.0 | 56.7 / 83.3 | 53.3 / 63.3 | 52.5 / 80.3 | 13.5 / 23.5 | 67.5 / 79.0 | 78.6 / 90.2 |
| Final-head PPO | 67.9 / 87.6 | 92.4 / 95.8 | 60.0 / 76.7 | 50.0 / 73.3 | 55.1 / 74.7 | 13.0 / 18.0 | 66.9 / 78.5 | 81.3 / 90.2 |
| Full-critic PPO | 69.4 / 88.6 | 92.4 / 96.2 | 56.7 / 76.7 | 46.7 / 56.7 | 51.5 / 74.2 | 12.0 / 23.0 | 67.0 / 78.5 | 78.4 / 89.6 |
| GRPO | 65.3 / 87.6 | 90.2 / 95.6 | 53.3 / 80.0 | 43.3 / 66.7 | 51.0 / 73.2 | 8.0 / 25.0 | 64.2 / 79.0 | 78.7 / 89.5 |
| RLOO | 62.7 / 91.2 | 89.8 / 96.8 | 66.7 / 73.3 | 43.3 / 63.3 | 53.5 / 74.2 | 7.0 / 19.0 | 65.8 / 79.5 | 81.3 / 89.8 |
| POISE adaptation | 65.3 / 88.6 | 92.0 / 96.6 | 53.3 / 83.3 | 43.3 / 73.3 | 50.5 / 77.8 | 10.0 / 20.0 | 66.6 / 79.8 | 81.3 / 89.5 |

## SmolLM3-3B

| Method | GURU | MATH-500 | AIME24 | AIME25 | GPQA | Zebra | HiTab | IFEval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Starting model | 27.5 / 67.9 | 82.8 / 95.8 | 46.7 / 70.0 | 26.7 / 56.7 | 26.3 / 77.8 | 0.0 / 1.0 | 33.0 / 69.0 | 60.3 / 84.1 |
| Mean MLC-PPO | 31.6 / 65.3 | 87.2 / 95.6 | 36.7 / 73.3 | 33.3 / 56.7 | 31.8 / 83.8 | 0.0 / 1.0 | 36.2 / 69.7 | 62.5 / 84.1 |
| Independent MLC-PPO | 35.8 / 62.7 | 89.0 / 95.6 | 43.3 / 73.3 | 33.3 / 56.7 | 35.4 / 75.8 | 0.5 / 1.5 | 35.5 / 68.6 | 62.8 / 85.6 |
| Final-head PPO | 29.0 / 63.7 | 87.2 / 95.6 | 36.7 / 76.7 | 20.0 / 53.3 | 31.8 / 85.9 | 0.5 / 0.0 | 33.7 / 67.7 | 60.3 / 84.7 |
| Full-critic PPO | 24.4 / 64.8 | 85.4 / 95.2 | 40.0 / 73.3 | 36.7 / 60.0 | 31.8 / 81.8 | 0.0 / 0.5 | 31.8 / 65.6 | 60.1 / 83.5 |
| GRPO | 25.9 / 65.8 | 85.8 / 95.2 | 30.0 / 70.0 | 23.3 / 60.0 | 29.3 / 80.8 | 0.0 / 0.0 | 36.5 / 69.2 | 60.4 / 86.0 |
| RLOO | 29.0 / 61.7 | 85.0 / 96.0 | 46.7 / 76.7 | 26.7 / 60.0 | 30.8 / 79.3 | 0.0 / 1.0 | 36.4 / 67.9 | 60.4 / 85.4 |
| POISE adaptation | 31.1 / 67.9 | 87.0 / 96.0 | 40.0 / 70.0 | 23.3 / 60.0 | 28.3 / 80.8 | 0.0 / 2.5 | 33.6 / 67.7 | 61.9 / 85.4 |

## OLMo3-7B

| Method | GURU | MATH-500 | AIME24 | AIME25 | GPQA | Zebra | HiTab | IFEval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Starting model | 23.3 / 51.8 | 78.0 / 95.0 | 16.7 / 50.0 | 20.0 / 33.3 | 39.9 / 83.3 | 0.0 / 0.0 | 35.5 / 64.6 | 78.9 / 89.5 |
| Mean MLC-PPO | 28.0 / 60.1 | 80.6 / 96.0 | 23.3 / 56.7 | 33.3 / 43.3 | 39.4 / 81.3 | 0.0 / 0.5 | 36.5 / 65.7 | 78.4 / 88.5 |
| Independent MLC-PPO | 32.1 / 63.7 | 82.2 / 95.8 | 26.7 / 60.0 | 26.7 / 46.7 | 40.4 / 82.3 | 1.0 / 2.5 | 39.8 / 68.9 | 79.1 / 88.7 |
| Final-head PPO | 28.0 / 62.7 | 83.0 / 94.2 | 30.0 / 70.0 | 26.7 / 50.0 | 40.4 / 79.8 | 0.0 / 1.0 | 36.4 / 65.3 | 78.4 / 89.5 |
| GRPO | 26.9 / 57.5 | 79.2 / 94.0 | 33.3 / 50.0 | 20.0 / 50.0 | 35.9 / 80.8 | 0.0 / 0.0 | 35.9 / 67.7 | 78.6 / 89.6 |
| RLOO | 29.0 / 59.1 | 80.2 / 94.6 | 20.0 / 56.7 | 16.7 / 53.3 | 41.4 / 81.3 | 0.0 / 0.5 | 36.4 / 67.1 | 78.6 / 88.9 |
| POISE adaptation | 34.2 / 56.5 | 83.4 / 94.4 | 23.3 / 60.0 | 26.7 / 40.0 | 40.4 / 79.3 | 0.0 / 1.0 | 42.0 / 68.5 | 78.7 / 89.1 |

