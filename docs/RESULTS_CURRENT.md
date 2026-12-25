# Collected research results

Updated December 25, 2026. The full GURU-trained checkpoint evaluation is complete for Qwen3-4B, SmolLM3-3B and OLMo3-7B: **184 checkpoint–benchmark pairs, 495,328 sampled responses, and all 7,797 tasks completed**. Historical greedy results are published alongside sampled pass@1/2/4/8, with the protocols kept separate.

[Final full tables](../results/guru_final_evaluations_2026-12-25/greedy_and_pass8_full_results.md) · [Final workbook](../results/guru_final_evaluations_2026-12-25/greedy_and_pass8_full_results.xlsx) · [All average ranks](../results/guru_final_evaluations_2026-12-25/AVERAGE_RANKS.md) · [Protocols and anonymized outcomes](../results/guru_final_evaluations_2026-12-25/README.md)

## Completed sampled evaluation: mean-reward ranks

Lower is better. Equal weight across GURU, MATH-500, AIME24, AIME25, GPQA Diamond, Zebra, HiTab and IFEval. Ties receive average ranks. This table ranks mean verifier reward, retaining partial credit; pass@8 ranks are separate.

| Method | Qwen3-4B | SmolLM3-3B | OLMo3-7B |
|---|---:|---:|---:|
| Starting model | 4.25 | 4.75 | 5.19 |
| Mean MLC-PPO | **2.75** | 2.88 | 4.25 |
| Independent MLC-PPO | 6.56 | 5.31 | **1.88** |
| Final-head PPO | 5.25 | 6.13 | 3.44 |
| Full-critic PPO | 5.44 | 5.94 | Not run |
| GRPO | 3.50 | 4.19 | 5.44 |
| RLOO | 3.75 | 4.19 | 5.06 |
| POISE adaptation | 4.50 | **2.63** | 2.75 |

Sampled evaluation uses eight responses/question, temperature 0.6 and top-p 0.95. Response caps are 16,384 for Qwen/SmolLM3 and 32,768 for OLMo. All comparisons use the same held-out questions within each model. These are single-training-seed results; rank differences alone do not establish significance. OLMo compares seven methods, the other families eight, so raw ranks are not cross-family performance comparisons. The archived snapshot below describes the earlier experiments and remains unchanged.

## Earlier cross-dataset snapshot

Snapshot: December 15, 2026. Scores are percentages. Training budgets count generated response tokens, not optimizer steps. The tables report latest completed checkpoints rather than selecting the best intermediate checkpoint.

[Full workbook](../results/consolidated_2026-12-15/all_results.xlsx) · [All measurements](../results/consolidated_2026-12-15/all_evaluations.csv) · [Every latest-completed table](../results/consolidated_2026-12-15/TABLES.md) · [Evidence and protocol notes](../results/consolidated_2026-12-15/README.md)

## GURU: greedy exact accuracy

GURU evaluations contain 193 held-out problems across five domains, excluding science. Columns are different model experiments, not a shared difficulty distribution across model families. All trained rows are approximately 10M tokens except Phi separate critic, which stopped around 5M.

| Method | Qwen3-4B | SmolLM3-3B | OLMo3-7B | Qwen3-1.7B | Phi-4-mini |
|---|---:|---:|---:|---:|---:|
| Starting model | 59.07 | 27.46 | 23.32 | 48.19 | 36.79 |
| Mean MLC | 73.06 | 31.61 | 27.98 | 47.15 | 36.27 |
| Independent MLC | 69.43 | 35.75 | 32.12 | 47.15 | 35.75 |
| Final-head PPO | 67.88 | 29.02 | 27.98 | 54.92 | 38.34 |
| Separate-critic PPO | 69.43 | 24.35 | — | 49.74 | 36.27† |
| GRPO | 65.28 | 25.91 | 26.94 | 52.85 | 36.79 |
| RLOO | 62.69 | 29.02 | 29.02 | 45.60 | 34.72 |
| POISE adaptation | 65.28 | 31.09 | 34.20 | 48.19 | 37.31 |

† Approximately 5M rather than 10M. Qwen3-4B and SmolLM3 use 16K response caps; OLMo and Qwen3-1.7B use 32K; Phi uses 16K. OLMo is `allenai/Olmo-3-7B-Instruct-DPO`, and Phi is `microsoft/Phi-4-mini-reasoning`. Mean reward and per-domain scores are retained separately in the workbook.

Mean MLC has the strongest greedy GURU result on Qwen3-4B; Independent MLC leads on SmolLM3. POISE leads on OLMo greedy GURU, while Mean MLC leads its sampled evaluation. Qwen3-1.7B and Phi do not show an MLC advantage.

## External evaluation after GURU training

The complete greedy and sampled external tables are in [TABLES.md](../results/consolidated_2026-12-15/TABLES.md). Benchmarks include MATH-500, GPQA Diamond, Zebra, AIME 2024/2025, HiTab and IFEval. Zebra exact success and partial-credit reward are separate metrics; IFEval strict and loose scores are also separate. Phi external evaluations were stopped before a complete matrix was collected.

Greedy MATH-500 summary:

| Method | Qwen3-4B | SmolLM3-3B | OLMo3-7B | Qwen3-1.7B |
|---|---:|---:|---:|---:|
| Starting model | 90.40 | 82.80 | 78.00 | 87.60 |
| Mean MLC | 93.00 | 87.20 | 80.60 | 88.20 |
| Independent MLC | 92.20 | 89.00 | 82.20 | 86.20 |
| Final-head PPO | 92.40 | 87.20 | 83.00 | 89.40 |
| Separate-critic PPO | 92.40 | 85.40 | — | 90.40 |
| GRPO | 90.20 | 85.80 | 79.20 | 88.80 |
| RLOO | 89.80 | 85.00 | 80.20 | 88.80 |
| POISE adaptation | 92.00 | 87.00 | 83.40 | 88.40 |

## DAPO-Math-17K: Qwen3-4B-Base

10M tokens, greedy decoding, 16K cap. Validation has 200 problems. Mean MLC deteriorated; RLOO was best on these final evaluations.

| Method | Checkpoint | validation | math500 | aime2024 | aime2025 |
|---|---|---:|---:|---:|---:|
| Starting model | base | 33.50 | 58.40 | 16.67 | 0.00 |
| Mean MLC | 10M | 21.50 | 58.40 | 0.00 | 6.67 |
| Independent MLC | 10M | 32.00 | 67.20 | 16.67 | 10.00 |
| Final-head PPO | 10M | 37.00 | 67.60 | 13.33 | 10.00 |
| Final-layer ensemble | 10M | 29.50 | 65.20 | 6.67 | 6.67 |
| GRPO | 10M | 42.50 | 71.60 | 10.00 | 10.00 |
| RLOO | 10M | 46.50 | 74.60 | 20.00 | 16.67 |
| POISE adaptation | 10M | 42.00 | 72.20 | 13.33 | 10.00 |

## DeepMath-103K: Qwen3-4B-Base

10M tokens, greedy decoding, 16K cap. A 10,000-problem training subset and a 200-problem held-out test were used. All final evaluations, including POISE and final-layer ensemble, are now complete.

| Method | Checkpoint | test | math500 | aime2024 | aime2025 |
|---|---|---:|---:|---:|---:|
| Starting model | base | 53.00 | 58.40 | 16.67 | 0.00 |
| Mean MLC | 10M | 60.00 | 68.20 | 16.67 | 13.33 |
| Independent MLC | 10M | 54.00 | 69.00 | 13.33 | 10.00 |
| Final-head PPO | 10M | 53.00 | 66.80 | 3.33 | 0.00 |
| Final-layer ensemble | 10M | 55.00 | 64.40 | 3.33 | 0.00 |
| GRPO | 10M | 58.00 | 66.00 | 13.33 | 3.33 |
| RLOO | 10M | 57.50 | 70.80 | 16.67 | 3.33 |
| POISE adaptation | 10M | 60.50 | 65.80 | 13.33 | 6.67 |

## IF-RLVR: Qwen3-4B

10M tokens. Strict instruction accuracy. Several methods improved IFBench, but no final checkpoint improved IFEval strict accuracy over the starting model.

| Method | Checkpoint | validation | ifbench | ifeval |
|---|---|---:|---:|---:|
| Starting model | base | 29.50 | 30.00 | 82.62 |
| Mean MLC | 10M | 33.50 | 34.00 | 82.26 |
| Independent MLC | 10M | 36.00 | 29.67 | 81.52 |
| Final-head PPO | 10M | 35.00 | 35.00 | 79.85 |
| GRPO | 10M | 32.00 | 32.33 | 80.41 |
| RLOO | 10M | 30.00 | 35.67 | 80.78 |
| POISE adaptation | 10M | 29.50 | 35.33 | 79.48 |

## DeepScaleR: Qwen2.5-Math-1.5B Base

10M tokens, 2K completion cap, earlier full-fine-tuning recipe. The trivial LOO baseline is a batch-reward control, distinct from prompt-group RLOO.

| Method | Checkpoint | math500 | aime2024 | aime2025 | amc2023 | minerva |
|---|---|---:|---:|---:|---:|---:|
| Starting model | base | 43.20 | 6.67 | 0.00 | 35.00 | 21.51 |
| Mean MLC | 10M | 70.80 | 10.00 | 0.00 | 47.50 | 25.66 |
| Final-head PPO | 10M | 70.20 | 16.67 | 3.33 | 47.50 | 24.91 |
| Separate-critic PPO | 10M | 69.80 | 13.33 | 3.33 | 47.50 | 25.66 |
| GRPO | 10M | 69.40 | 6.67 | 6.67 | 45.00 | 26.42 |
| Trivial LOO | 10M | 69.00 | 13.33 | 0.00 | 50.00 | 25.28 |

## DeepScaleR: Qwen2.5-Math-1.5B-Instruct

40M tokens, 2K completion cap, earlier full-fine-tuning recipe. These historical results remain separate from the later Qwen3 LoRA studies.

| Method | Checkpoint | math500 | aime2024 |
|---|---|---:|---:|
| Starting model | base | 75.40 | 10.00 |
| Mean MLC | 40M | 77.40 | 16.67 |
| Final-head PPO | 40M | 75.60 | 20.00 |
| Separate-critic PPO | 40M | 76.20 | 13.33 |
| GRPO | 40M | 77.40 | 13.33 |

## POLARIS: Qwen3-4B-Base

Seed 42, 8K cap. Independent MLC only has a 1M evaluation in this setting; other trained rows below reached 10M. Seed-43 5M results remain in the full tables.

| Method | Checkpoint | math500 | aime2024 | aime2025 | amc2023 | minerva |
|---|---|---:|---:|---:|---:|---:|
| Starting model | base | 63.80 | 10.00 | 0.00 | 55.00 | 28.68 |
| Mean MLC | 10M | 76.20 | 10.00 | 10.00 | 50.00 | 40.00 |
| Independent MLC | 1M | 73.80 | 13.33 | 6.67 | 55.00 | 30.57 |
| Final-head PPO | 10M | 77.60 | 10.00 | 6.67 | 57.50 | 36.98 |
| Separate-critic PPO | 10M | 74.00 | 10.00 | 3.33 | 52.50 | 38.87 |
| GRPO | 10M | 75.00 | 6.67 | 10.00 | 47.50 | 39.62 |
| Trivial baseline | 10M | 76.40 | 10.00 | 10.00 | 60.00 | 39.62 |

## Earlier pilots and critic diagnostics

The workbook also preserves the early corrected 100-update PPO comparison, early DAPO evaluation, DeepScaleR warm-restart experiment, stopped partial Qwen3-4B DeepScaleR evaluation, and offline critic studies. They are separate cohorts rather than pooled into the main comparisons.

- Original GSM8K multi-layer mean value MSE was 0.082016 versus 0.084848 for the final-layer ensemble. The paired difference interval included zero, and later reward/gold-label defects limit its interpretation.
- In the Qwen3-4B GURU layer study, all-layer mean MSE was 0.0740 versus 0.0690 for the final-layer head inside that ensemble. This is not a comparison against a separately trained final-head PPO critic.
- The Qwen3-1.7B gradient-variance diagnostic was inconclusive: ratio 0.962, interval [0.853, 1.131].

## Limits on the claims

Most settings have one training seed. AIME benchmarks have only 30 problems each. Our POISE adaptation is not a claim of exact official reproduction. Logged trainer memory excludes the independent vLLM process, and logged elapsed segments are not complete end-to-end GPU-hours. Historical source dates, caps, checkpoint milestones and protocol fields should be preserved when using these results.

The results support useful MLC gains in specific GURU model settings. They do not establish universal superiority over final-head PPO, RLOO, GRPO or a separate critic.
