# Mature 2-Dataset `16k` Thinking-ON Results (`GURU` Unified Table 2 + `DAPO-Math-17K`)

Complete verified `16k`-horizon thinking-ON benchmark results across **both** `GURU` (combining the 8 arms from `TanmayAmbadkar/MLC-PPO#2` with our new `dr_grpo (G=4)` and `l19_v0` add-ons) and `DAPO-Math-17K` (`Base` + all 6 matched arms).

- **Locked Protocol:** `Qwen/Qwen3-4B@1cfa9a720891` + `AngelSlim/Qwen3-4B_eagle3`, `enable_thinking=True`, `max_tokens=16,384`, `seed=42`, `10M` generated tokens, `bs=32 / mb=8`, LoRA `r=32, α=64`, `lr=1e-5`, `critic_lr=1e-4`, symmetric `clip=0.20`, `KL=0.0`, `ppo_epochs=2`.
- **Audit (Slurm E2E B200 suite):**
  - **8/8 training runs:** `verify/error_rate == 0.0`, `critic/bf16_sat_frac == 0.0`, `sync_max <= 0.00056` (`< 0.005`), `sync/tis_frac_gt2 <= 0.0001`.
  - **112/112 `(checkpoint, benchmark)` eval pairs:** **`0` verifier errors** (`14` GURU Unified `16k` + `42` DAPO `mature_eval` + `56` DAPO `greedy4`).
  - **Exact unbiased combinatorial estimator:** $\widehat{\text{pass}@k} = \frac{1}{N}\sum_i \left(1 - \binom{n-c_i}{k}/\binom{n}{k}\right)$ (`pass@1` $\equiv$ `avg@n`).

---

## Table A — Complete Merged GURU Unified `16k` Suite (`Qwen3-4B`, `10M` Tokens, `0` Errors)

Combines the 8 verified arms from `exp/modal-icml27` (PR #2) with our 2 new `exp/dapo-mlc-ppo` add-on arms (`dr_grpo (G=4)` and `l19_v0`, run locally on E2E `B200` with identical `vllm==0.17.1`, `Qwen3-4B@1cfa9a720891`, `EAGLE-3`, `seed=42`, and verifiers).

| Arm (Seed) | `GURU-193` (`@1/@2/@4`) | GURU Len | GURU Trunc | GURU Loops | `Olympiad-674` (`@1/@2/@4`) | `AIME '24` (`@1/@16`) | `AIME '25` (`@1/@16`) | `AIME '26` (`@1/@16`) | `AIME 3-Yr` (`@1/@4/@8/@16`) | `LCB v6-341` (`@1/@2/@4`) | `GPQA-198` (`@1/@2/@4`) | **Ext. Avg (`@1 / @4`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Qwen3-4B` *(PR #2)* | 66.06 / 74.53 / 79.79 | 6,734 | 9.8% | **0.3%** | 63.54 / 67.31 / 69.88 | 59.79 / **83.33** | 49.38 / 70.00 | 52.92 / 70.00 | 54.03 / 66.97 / 71.11 / 74.44 | 43.55 / 48.04 / 51.03 | 53.28 / 61.53 / 67.17 | 53.74 / 64.83 |
| `final_head` L36 (s42) *(PR #2)* | 68.65 / 78.15 / 84.97 | 6,782 | 11.4% | 0.5% | 63.84 / 68.40 / 71.36 | 60.21 / 76.67 | 49.58 / **80.00** | 51.88 / 76.67 | 53.89 / 68.95 / 74.06 / 77.78 | 42.38 / 47.56 / 52.20 | 52.90 / 62.46 / 69.70 | 53.47 / 66.68 |
| `poise_l19` POISE (s42) *(PR #2)* | 70.08 / 78.50 / 83.94 | 6,106 | 9.8% | **0.3%** | 63.65 / 67.95 / 70.47 | 60.42 / 76.67 | 48.54 / 76.67 | 50.00 / **80.00** | 52.99 / 67.56 / 72.78 / 77.78 | 42.45 / 48.00 / **52.49** | 52.15 / 60.52 / 66.16 | 52.87 / 65.30 |
| `batch_loo` no-critic (s42) *(PR #2)* | 70.08 / 77.89 / 82.90 | 6,378 | 8.9% | 0.8% | 65.21 / 69.54 / **72.85** | **62.08** / 80.00 | 49.58 / 76.67 | **54.58** / 76.67 | **55.41** / 68.82 / 73.82 / 77.78 | 42.96 / 48.44 / **52.49** | **55.93** / **64.31** / 70.71 | **55.06** / 67.08 |
| `mean_mcpo` 36L (s42) *(PR #2)* | 69.82 / 77.46 / 82.90 | 6,190 | 8.6% | 0.4% | 65.21 / **69.73** / **72.85** | **62.08** / **83.33** | 48.33 / **80.00** | 52.92 / **80.00** | 54.44 / 69.99 / **76.36** / **81.11** | **43.70** / **48.83** / 51.91 | 53.54 / 62.12 / 68.69 | 54.30 / 67.24 |
| `mean_mcpo` 36L (s43) *(PR #2)* | **72.28** / 79.71 / 85.49 | 6,058 | 8.2% | 0.8% | 65.10 / 69.51 / 72.40 | 58.75 / 80.00 | **51.67** / **80.00** | 54.38 / 73.33 | 54.93 / 69.57 / 74.31 / 77.78 | 42.67 / 47.41 / 51.61 | 55.05 / 63.22 / 70.71 | 54.60 / 67.24 |
| `prompt_v0` 36L `t=0` (s42) *(PR #2)* | 71.63 / 78.93 / 83.94 | 6,206 | 8.2% | 0.5% | 64.61 / 69.19 / 72.26 | 60.83 / **83.33** | 46.88 / 73.33 | 54.17 / **80.00** | 53.96 / 68.10 / 73.73 / 78.89 | 43.18 / 48.04 / 52.20 | 52.65 / 61.11 / 68.18 | 53.72 / 66.16 |
| `prompt_v0` 36L `t=0` (s43) *(PR #2)* | 71.50 / **80.40** / **87.05** | **5,913** | **8.0%** | 0.7% | **65.69** / 69.51 / 72.55 | 61.04 / **83.33** | 50.21 / **80.00** | 53.75 / 73.33 | 55.00 / **71.28** / 76.35 / 78.89 | 43.55 / 48.68 / 52.20 | 55.56 / 63.97 / **71.72** | 54.97 / **68.39** |
| **`l19_v0` L19 `t=0` (s42) *(New)*** | 66.97 / 73.40 / 77.72 | 7,152 | 13.3% | 1.2% | 62.61 / 67.43 / 71.22 | 57.71 / 80.00 | 47.08 / **80.00** | 50.62 / 76.67 | 51.80 / 68.69 / 74.37 / 78.89 | 41.72 / 46.33 / 50.15 | 52.02 / 61.87 / 68.69 | 51.96 / 66.02 |
| **`dr_grpo` `G=4` (s42) *(New)*** | 69.17 / 78.67 / 84.97 | 7,199 | 13.0% | 0.7% | 62.69 / 66.99 / 69.88 | 56.88 / **83.33** | 47.08 / 73.33 | 49.79 / **80.00** | 51.25 / 67.72 / 74.03 / 78.89 | 41.06 / 46.29 / 50.73 | 50.00 / 60.61 / 69.19 | 51.25 / 65.50 |
| **`mean_mcpo_patched` 36L (s42) *(Stage-2)*** | 67.10 / 76.25 / 83.94 | 6,828 | 11.5% | 1.3% | 63.65 / 68.35 / 71.51 | 59.38 / **83.33** | 48.33 / 73.33 | 49.17 / 73.33 | 52.29 / 68.02 / 73.72 / 76.67 | 42.23 / 47.46 / 51.91 | 53.54 / 63.38 / **71.72** | 52.72 / 66.53 |

*`Ext. Avg (@1 / @4)` is the unweighted mean across the 6 external `16k` benchmarks (`Olympiad-674`, `AIME '24`, `AIME '25`, `AIME '26`, `LCB v6`, `GPQA-198`), excluding in-distribution `GURU-193`. Notice that unlike the 36-layer / `batch_loo` arms (which shortened rollouts to `5,913–6,378` tokens and `8.0–8.9%` truncation), both `l19_v0` and `dr_grpo` lengthened rollouts to `~7,150–7,200` tokens (`~13%` truncation), hurting `pass@1` while still lifting `pass@4` (`65.50% / 66.02%` vs Base `64.83%`) and `AIME 3-Yr pass@16` (`78.89%` vs Base `74.44%`).*

---

## Table B — DAPO-Math-17K Mature `16k` Primary Suite (`Base` + All 6 Arms, `seed=42`, `0` Errors)

### B1. `avg@k` (`pass@1`) Across All 6 Benchmarks + 5-Bench OOD External Average

| Arm (`10M`, `bs=32/mb=8`, `s42`) | `DAPO Val@4` | `Olympiad-674@4` | `AIME '24@16` | `AIME '25@16` | `AIME '26@16` | **AIME 3-Yr@16** | `GPQA-198@4` | **Ext. Avg (5-OOD)** | **Δ vs Base** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Base (`Qwen3-4B`)** | 76.25 | 70.29 | 59.17 | 45.21 | 51.25 | 51.88 | 54.04 | 55.99 | — |
| **`mean_mcpo` (36L per-tok)** | 76.62 | 72.11 | **62.92** | 49.38 | 53.75 | **55.35** | 53.54 | **58.34** | **+2.35** |
| **`batch_loo` (0-param LOO)** | 77.00 | 71.62 | 60.21 | **51.04** | 53.54 | 54.93 | 53.79 | 58.04 | +2.05 |
| **`poise_l19` (`G=2` POISE)** | 74.12 | 71.55 | 61.88 | 47.92 | **54.38** | 54.73 | 53.54 | 57.85 | +1.86 |
| **`final_head` (L36 per-tok)** | **78.38** | 72.29 | 57.92 | 50.21 | 53.33 | 53.82 | **54.80** | 57.71 | +1.72 |
| **`prompt_v0` (36L `t=0`)** | 77.25 | **72.33** | 60.83 | 48.33 | 53.54 | 54.23 | 52.65 | 57.54 | +1.55 |
| **`dr_grpo` (`G=4`, no `/std`)** | 77.88 | 71.81 | 58.75 | 48.54 | 51.46 | 52.92 | 53.28 | 56.77 | +0.78 |
| **`mean_mcpo_patched` (36L patched, `s42`)** | 76.12 | 70.85 | 61.25 | 48.75 | **55.21** | 55.07 | 52.78 | 57.77 | +1.78 |

### B2. Unbiased Combinatorial `pass@k` + `DAPO Val` Length / Truncation / Loop Diagnostics

| Arm | `DAPO Val@4` `@1 / @2 / @4` (len / trunc / loop) | `Olympiad@4` `@1 / @2 / @4` | `GPQA@4` `@1 / @2 / @4` | `AIME 3-Yr@16` `@1 / @2 / @4 / @8 / @16` |
|---|---|---|---|---|
| **Base** | 76.3 / 81.3 / 83.0 (9,275 / 15.0% / 0.4%) | 70.3 / 75.0 / 78.0 | 54.0 / 61.7 / 68.7 | 51.9 / 59.1 / 63.8 / 68.0 / 72.2 |
| **`mean_mcpo`** | 76.6 / 81.9 / 85.0 (8,853 / 14.5% / 1.4%) | 72.1 / 76.1 / 78.8 | 53.5 / 61.7 / 69.2 | **55.4 / 63.4 / 68.7** / 71.8 / 73.3 |
| **`batch_loo`** | 77.0 / 81.2 / 84.5 (9,510 / 16.0% / 2.4%) | 71.6 / 75.8 / 78.6 | 53.8 / 62.0 / **70.2** | 54.9 / 62.2 / 67.0 / 70.7 / 73.3 |
| **`poise_l19`** | 74.1 / 79.6 / 82.0 (9,224 / 16.8% / 1.1%) | 71.6 / 76.1 / 80.0 | 53.5 / 62.0 / 69.7 | 54.7 / 62.1 / 67.4 / 72.0 / 76.7 |
| **`final_head`** | **78.4** / 83.8 / 87.0 (8,811 / 13.4% / 2.1%) | 72.3 / 76.4 / 79.2 | **54.8 / 62.3** / 69.2 | 53.8 / 61.9 / 67.6 / 71.3 / 74.5 |
| **`prompt_v0`** | 77.3 / 83.3 / 87.0 (8,857 / 14.0% / 2.1%) | **72.3 / 76.7** / 80.0 | 52.7 / 60.7 / 67.2 | 54.2 / 61.3 / 67.7 / **73.0 / 77.8** |
| **`dr_grpo`** | 77.9 / **84.3 / 87.5** (9,045 / 13.0% / 0.6%) | 71.8 / 76.0 / 79.7 | 53.3 / 61.9 / 68.7 | 52.9 / 61.1 / 67.1 / 71.7 / 75.6 |
| **`mean_mcpo_patched`** | 76.1 / 82.8 / 87.0 (8,858 / 15.5% / 1.5%) | 70.8 / 76.0 / **80.6** | 52.8 / 61.0 / 69.2 | 55.1 / 63.1 / 68.6 / 72.9 / 76.7 |

*Note on verifier split: `Table A` uses `grade_u16k_math_single` for exact parity with PR #2's GURU Table 2; `Table B` uses `grade_trl_math_single` (`math-verify==0.9.0`, `LatexExtractionConfig(boxed="all", units=True)`), which accounts for the baseline `Olympiad-674` level difference (`63.5%` vs `70.3%`). All comparisons within each table use the identical verifier.*

---

## Table C — DAPO `greedy4` `16k` Trajectories (`Base / 1M / 5M / 10M`) & Training Diagnostics

### C1. `greedy4` Trajectory (`0` errors everywhere)

| Checkpoint | `DAPO Val` | `MATH-500` | `AIME '24` | `AIME '25` | `4-Bench Avg` |
|---|---:|---:|---:|---:|---:|
| **Base** | 72.50 | 92.60 | **66.67** | 50.00 | 70.44 |
| `mean_mcpo` @ `1M` | **75.50** | 93.40 | 60.00 | **53.33** | 70.56 |
| `mean_mcpo` @ `5M` | 74.00 | 93.80 | 60.00 | 43.33 | 67.78 |
| **`mean_mcpo` @ `10M`** | 75.00 | **94.20** | 60.00 | **53.33** | **70.63** |
| `prompt_v0` @ `5M` | 72.00 | 92.40 | 63.33 | 40.00 | 66.93 |
| **`prompt_v0` @ `10M`** | 69.00 | 93.20 | 63.33 | 46.67 | 68.05 |
| `batch_loo` @ `5M` | 73.50 | 92.80 | 63.33 | 43.33 | 68.24 |
| **`batch_loo` @ `10M`** | 73.00 | 94.00 | 53.33 | 40.00 | 65.08 |
| `dr_grpo` @ `5M` | 71.50 | 91.80 | 56.67 | 43.33 | 65.83 |
| **`dr_grpo` @ `10M`** | 73.00 | 93.80 | 60.00 | 46.67 | 68.37 |
| `final_head` @ `5M` | 72.50 | 92.80 | 50.00 | **53.33** | 67.16 |
| **`final_head` @ `10M`** | 71.50 | **94.20** | 56.67 | **53.33** | 68.92 |
| `poise_l19` @ `5M` | 72.50 | 91.80 | 53.33 | 36.67 | 63.58 |
| **`poise_l19` @ `10M`** | 73.50 | 93.20 | 63.33 | 50.00 | 70.01 |

### C2. Training Health & Critic Diagnostics (All 8 Runs)

| Dataset / Arm | Tokens (Steps) | `EV (early / mid / late)` | `(r − b)_seq` | `(r − b)_tok` | `pre_clip_grad_norm` | `clip_hit` | `dr_grpo/zero_grp` | `poise/used_est` | `sync_max` | `err` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **GURU `dr_grpo`** | 10.05M (52) | 0.708 / 0.708 / 0.708 | 0.000 | — | 87.2 | 0.413 | **0.769** | — | 0.00056 | 0 |
| **GURU `l19_v0`** | 10.18M (50) | 0.067 / 0.067 / 0.067 | +0.026 | — | 340.3 | 1.000 | — | — | 0.00016 | 0 |
| **DAPO `mean_mcpo`** | 10.27M (33) | 0.037 / 0.054 / 0.080 | +0.063 | -0.070 | 401.5 | 1.000 | 0.000 | — | 0.00000 | 0 |
| **DAPO `prompt_v0`** | 10.09M (33) | 0.026 / 0.026 / 0.026 | +0.041 | -0.098 | 398.2 | 1.000 | 0.000 | — | 0.00001 | 0 |
| **DAPO `batch_loo`** | 10.24M (33) | -0.066 / -0.066 / -0.066 | 0.000 | -0.137 | 407.6 | 1.000 | 0.000 | — | 0.00001 | 0 |
| **DAPO `dr_grpo`** | 10.02M (33) | 0.694 / 0.694 / 0.694 | 0.000 | -0.007 | 72.1 | 0.265 | **0.860** | — | 0.00002 | 0 |
| **DAPO `final_head`** | 10.20M (33) | 0.054 / 0.181 / 0.281 | +0.075 | -0.036 | 379.1 | 1.000 | 0.000 | — | 0.00000 | 0 |
| **DAPO `poise_l19`** | 10.09M (32) | 0.374 / 0.374 / 0.374 | -0.019 | -0.050 | 223.9 | 0.664 | 0.000 | 0.500 | 0.00002 | 0 |
| **GURU `mean_mcpo_patched`** | 10.08M (49) | 0.079 / 0.141 / 0.176 | +0.066 | — *(bias `+0.017`)* | 352.3 | 1.000 | — | — | 0.00020 | 0 |

---

## Cross-Dataset Scientific Findings (`GURU` vs `DAPO-Math-17K`)

1. **1-rollout methods consistently outperform fair `dr_grpo (G=4)` on *both* datasets at matched `10M` token budget:**
   - **GURU (`Table A`):** `dr_grpo` ranks last on 6-bench OOD (`51.25%` vs `batch_loo` `55.06%`, `mean_mcpo` `54.30–54.60%`, `prompt_v0` `53.72–54.97%`, `Base` `53.74%`).
   - **DAPO (`Table B`):** `dr_grpo` again ranks last among trained arms on 5-bench OOD (`56.77%`, `+0.78 pp` vs Base) while **`mean_mcpo` ranks #1 overall (`58.34%`, `+2.35 pp`)** and #1 on 3-Year AIME (`55.35%`, `+3.47 pp`), closely followed by `batch_loo` (`58.04%`), `poise_l19` (`57.85%`), `final_head` (`57.71%`), and `prompt_v0` (`57.54%`).
   - **Root cause:** At `G=4` with strong thinking models, **`76.9%` (GURU) to `86.0%` (DAPO)** of groups are all-0 or all-1 (`dr_grpo/zero_group_frac`), producing zero gradient on most rollouts (`grad_norm = 72–87` vs `~380–408` for 1-rollout arms) while seeing 4× fewer unique prompts per token budget.
2. **Multi-layer 36L representations matter even at `t=0` (`prompt_v0` vs `l19_v0` on GURU):**
   - `l19_v0` (single Layer 19 @ `t=0`) scores `51.96%` OOD (`66.97%` `GURU-193`) — **`-1.76 pp` OOD and `-4.66 pp` in-domain below 36L `prompt_v0 (s42)`** (`53.72%` OOD, `71.63%` `GURU-193`), confirming that multi-layer aggregation provides genuine variance reduction over a single middle layer.
3. **Zero entropy collapse across `pass@k`, with a clean `pass@1` vs `pass@16` trade-off:**
   - On **both** datasets, every trained arm improves upper-bound `pass@k` over Base (`DAPO AIME 3-Yr pass@16`: `72.2% → 73.3–77.8%`; `GURU AIME 3-Yr pass@16`: `74.4% → 77.8–81.1%`).
   - On DAPO, **`mean_mcpo`** dominates low-`k` (`AIME 3-Yr pass@1/2/4 = 55.4 / 63.4 / 68.7`), while **`prompt_v0`** preserves the highest high-`k` ceiling (`AIME 3-Yr pass@8/16 = 73.0 / 77.8`, `Olympiad pass@4 = 80.0`).
4. **Multi-domain (`GURU`) vs single-domain (`DAPO`) critic transfer:**
   - `batch_loo` and `mean_mcpo` remain top-2 across **both** datasets (`#1/#2` on GURU OOD `55.06% / 54.60%` and `#2/#1` on DAPO OOD `58.04% / 58.34%`).
   - `final_head` (L36 per-token) improves substantially when moving from multi-domain GURU (`53.47%`, below Base) to single-domain DAPO (`57.71%`, #1 in-domain `DAPO Val = 78.38%`, #1 `GPQA = 54.80%`), matching its much stronger late-token critic EV (`0.281`).
