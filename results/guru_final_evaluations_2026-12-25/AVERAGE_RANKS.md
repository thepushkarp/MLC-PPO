# Average ranks: completed greedy and sampled evaluations

Lower is better. All eight benchmarks receive equal weight; tied scores share their average occupied rank. Reward ranks retain fractional verifier credit; pass@1 and pass@8 require full correctness. All methods are ranked within their model family.

## Qwen3-4B

| Method | Greedy reward rank | Sampled reward rank | Sampled pass@1 rank | Sampled pass@8 rank |
|---|---:|---:|---:|---:|
| Starting model | 6.75 | 4.25 | 4.00 | 4.81 |
| Mean MLC-PPO | 2.00 | 2.75 | 3.38 | 3.56 |
| Independent MLC-PPO | 3.38 | 6.56 | 5.94 | 3.19 |
| Final-head PPO | 3.00 | 5.25 | 4.88 | 5.50 |
| Full-critic PPO | 4.00 | 5.44 | 5.56 | 5.69 |
| GRPO | 6.63 | 3.50 | 3.13 | 5.38 |
| RLOO | 5.00 | 3.75 | 4.25 | 4.56 |
| POISE adaptation | 5.25 | 4.50 | 4.88 | 3.31 |

## SmolLM3-3B

| Method | Greedy reward rank | Sampled reward rank | Sampled pass@1 rank | Sampled pass@8 rank |
|---|---:|---:|---:|---:|
| Starting model | 5.69 | 4.75 | 4.56 | 4.75 |
| Mean MLC-PPO | 3.31 | 2.88 | 3.06 | 4.06 |
| Independent MLC-PPO | 1.81 | 5.31 | 5.06 | 4.75 |
| Final-head PPO | 4.94 | 6.13 | 6.06 | 5.06 |
| Full-critic PPO | 5.81 | 5.94 | 5.63 | 5.50 |
| GRPO | 5.50 | 4.19 | 5.00 | 4.38 |
| RLOO | 4.44 | 4.19 | 4.00 | 4.00 |
| POISE adaptation | 4.50 | 2.63 | 2.63 | 3.50 |

## OLMo3-7B

| Method | Greedy reward rank | Sampled reward rank | Sampled pass@1 rank | Sampled pass@8 rank |
|---|---:|---:|---:|---:|
| Starting model | 5.69 | 5.19 | 5.19 | 5.06 |
| Mean MLC-PPO | 4.31 | 4.25 | 4.19 | 4.19 |
| Independent MLC-PPO | 2.25 | 1.88 | 1.88 | 2.44 |
| Final-head PPO | 3.81 | 3.44 | 3.44 | 3.56 |
| GRPO | 5.13 | 5.44 | 5.44 | 4.56 |
| RLOO | 4.50 | 5.06 | 5.13 | 3.81 |
| POISE adaptation | 2.31 | 2.75 | 2.75 | 4.38 |

OLMo has seven methods because no separate-full-critic run was completed. Qwen and SmolLM3 have eight. These ranks are not cross-family performance comparisons. Single training seed; rankings alone do not establish significance.
