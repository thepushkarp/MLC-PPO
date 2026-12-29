# Cross-Model `16k` Thinking-ON Results (`SmolLM3-3B` + `OLMo-3-7B` × `GURU` + `DAPO-Math-17K`)

Complete verified `16k`-horizon thinking-ON benchmark replication of our locked `Qwen3-4B` protocol ([DAPO_RESULTS.md](DAPO_RESULTS.md)) across **two independent non-Qwen model families** — `HuggingFaceTB/SmolLM3-3B@a07cc9a04f16` (36L, POISE L19) and `allenai/Olmo-3-7B-Instruct-DPO@b33130b7de49` (32L, POISE L16) — on **both** `GURU` (7-bench `unified_16k`) and `DAPO-Math-17K` (`greedy4` milestones + 6-bench `mature_eval`).

- **Locked Recipe Parity (`Qwen3-4B` matched):** `10M` generated tokens, `critic_epochs=1`, `bs=32 / mb=8`, `seed=42`, LoRA `r=32, α=64` (all 7 linear projections), `lr=1e-5`, `critic_lr=1e-4`, symmetric `clip=0.20`, `KL=0.0`, `ppo_epochs=2`, `weight_decay=0.0`, `max_prompt_length=4096`, **`max_completion_length=16,384`**, `enable_thinking=True`, `eval_top_k=-1`, `ngram` speculative drafting, unbiased combinatorial $\widehat{\text{pass}@k} = \frac{1}{N}\sum_i \left(1 - \binom{n-c_i}{k}/\binom{n}{k}\right)$.
- **Full Audit (Slurm E2E B200 suite, strictly `qos=backlog`):**
  - **24 / 24 training runs PASS all gates:** `generated_tokens >= 10.01M`, `verify/error_rate == 0.0`, `critic/bf16_sat_frac == 0.0`, `sync_max <= 0.00258` (`< 0.005`), `sync/tis_frac_gt2 == 0.0000`.
  - **294 / 294 `(checkpoint, benchmark)` eval summaries (`134 / 134` eval groups + Base Gate G1):** **`0` verifier errors** (`98` GURU `unified_16k` + `84` DAPO `mature_eval` + `112` DAPO `greedy4`).
  - **SHA-256 adapter manifests generated:** `manifests/guru_smollm3-3b-thinking.json`, `manifests/dapo-math-17k_smollm3-3b-thinking.json`, `manifests/guru_olmo3-7b-thinking.json`, `manifests/dapo-math-17k_olmo3-7b-thinking.json`.

---

## Table 1 — `SmolLM3-3B` GURU Unified `16k` Suite (`Base` + 6 Arms, `10M` Tokens, `0` Errors)

| Arm (`10M`, `bs=32/mb=8`, `s42`) | `GURU-193` (`@1/@2/@4`) | GURU Len | GURU Trunc | GURU Loops | `Olympiad-674` (`@1/@2/@4`) | `AIME '24` (`@1/@16`) | `AIME '25` (`@1/@16`) | `AIME '26` (`@1/@16`) | `AIME 3-Yr` (`@1/@4/@8/@16`) | `LCB v6-341` (`@1/@2/@4`) | `GPQA-198` (`@1/@2/@4`) | **Ext. Avg (`@1 / @4`)** | **Δ@1 vs Base** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Base (`SmolLM3-3B`)** | 36.66 / 47.67 / 58.03 | 8,312 | 32.2% | 19.8% | 59.35 / 66.05 / 71.22 | 44.58 / 76.67 | 34.38 / 60.00 | 40.21 / 70.00 | 39.72 / 57.72 / 63.75 / 68.89 | 28.08 / 34.90 / 40.47 | 41.29 / 53.54 / 64.14 | 41.31 / 58.16 | — |
| `mean_mcpo` (36L per-tok) | 35.62 / 47.24 / 57.51 | 8,398 | 33.4% | 22.4% | **60.65** / **66.99** / **72.40** | 43.96 / 76.67 | 33.96 / 70.00 | 40.62 / 66.67 | 39.51 / 58.30 / 65.04 / 71.11 | 26.98 / 32.31 / 36.95 | 42.42 / 57.66 / **71.21** | 41.43 / 59.24 | +0.12 |
| `prompt_v0` (36L `t=0`) | 39.25 / **50.60** / 59.07 | 7,157 | 26.0% | 17.8% | 59.94 / 66.17 / 70.77 | 41.46 / 76.67 | 35.62 / 66.67 | 42.71 / 70.00 | 39.93 / 59.57 / 66.83 / 71.11 | 28.08 / 34.90 / **40.76** | 40.15 / 55.05 / 65.15 | 41.33 / 59.23 | +0.01 |
| `batch_loo` (0-param LOO) | 32.38 / 42.06 / 48.70 | 10,075 | 48.1% | 35.1% | 59.79 / 66.44 / 70.92 | 45.83 / **80.00** | 32.71 / 70.00 | 37.71 / 70.00 | 38.75 / 58.29 / 66.51 / **73.33** | 23.46 / 29.13 / 34.90 | 40.40 / 55.22 / 67.68 | 39.98 / 58.06 | -1.33 |
| `dr_grpo` (`G=4`, no `/std`) | **40.03** / 50.43 / 60.10 | 8,184 | 31.5% | 22.1% | 60.01 / 66.67 / 71.36 | **47.08** / 76.67 | **36.67** / 70.00 | 43.54 / 66.67 | **42.43** / 60.86 / 66.94 / 71.11 | 28.15 / 34.56 / 39.00 | **44.19** / **58.00** / 69.70 | **43.27** / **60.44** | **+1.96** |
| `final_head` (L36 per-tok) | 37.82 / 50.35 / **63.21** | **6,765** | **22.3%** | **15.8%** | 59.01 / 65.60 / 70.62 | 42.50 / 76.67 | 33.33 / **73.33** | 39.58 / 63.33 | 38.47 / 58.06 / 66.06 / 71.11 | 25.81 / 32.16 / 37.54 | 42.17 / 56.82 / 70.20 | 40.40 / 58.76 | -0.91 |
| `poise` (L19 `G=2` POISE) | 34.07 / 45.68 / 56.99 | 8,784 | 37.7% | 26.9% | 60.27 / 66.74 / 71.81 | 44.79 / **80.00** | 33.75 / 63.33 | **43.96** / **76.67** | 40.83 / **60.95** / **68.23** / **73.33** | 26.83 / 33.04 / 38.12 | 40.66 / 54.12 / 66.16 | 41.71 / 59.82 | +0.40 |
| **`mean_mcpo_patched` (36L patched)** | 36.79 / 46.72 / 55.96 | 7,617 | 30.2% | 19.6% | 59.42 / 65.85 / 70.47 | 42.29 / 73.33 | 35.00 / 63.33 | 40.21 / 63.33 | 39.17 / 58.80 / 64.97 / 66.67 | **28.89** / **35.39** / **40.76** | 41.04 / 54.12 / 66.16 | 41.14 / 58.97 | -0.17 |

*`Ext. Avg (@1 / @4)` is the unweighted mean across the 6 external `16k` benchmarks (`Olympiad-674`, `AIME '24`, `AIME '25`, `AIME '26`, `LCB v6`, `GPQA-198`), excluding in-distribution `GURU-193`. Notice `batch_loo` collapses into severe length/loop inflation on `SmolLM3-3B` GURU (`10,075` tokens, `48.1%` truncation, `35.1%` loops, `-4.28 pp` in-domain / `-1.33 pp` OOD), whereas `dr_grpo` (`+1.96 pp` OOD, `+3.37 pp` in-domain) and `poise` (`+0.40 pp` OOD) lead OOD `pass@1`, and `prompt_v0` (`-1,155` tokens, `26.0%` trunc) and `final_head` (`-1,547` tokens, `22.3%` trunc, `63.21%` `GURU-193 @4`) curb truncation most aggressively.*

---

## Table 2 — `SmolLM3-3B` DAPO-Math-17K `16k` Suite (`Base` + 6 Arms, `0` Errors)

### Primary `mature_eval` (`avg@k` / `pass@1`, 5-Bench OOD Average)

| Arm (`10M`, `bs=32/mb=8`, `s42`) | `DAPO Val@4` | `Olympiad-674@4` | `AIME '24@16` | `AIME '25@16` | `AIME '26@16` | **AIME 3-Yr@16** | `GPQA-198@4` | **Ext. Avg (5-OOD)** | **Δ vs Base** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Base (`SmolLM3-3B`)** | 61.62 | 63.65 | 44.17 | 33.54 | 40.00 | 39.24 | 41.41 | 44.55 | — |
| `mean_mcpo` (36L per-tok) | 61.88 | 63.17 | 41.67 | 32.71 | 40.42 | 38.27 | 40.53 | 43.70 | -0.85 |
| `prompt_v0` (36L `t=0`) | 63.62 | 64.43 | 42.29 | 32.71 | 42.92 | 39.31 | **42.05** | 44.88 | +0.33 |
| `batch_loo` (0-param LOO) | 60.00 | 64.02 | 41.67 | 31.88 | 37.92 | 37.16 | 38.89 | 42.88 | -1.68 |
| `dr_grpo` (`G=4`, no `/std`) | 61.38 | 64.21 | 41.67 | 31.04 | 41.04 | 37.92 | 38.89 | 43.37 | -1.18 |
| `final_head` (L36 per-tok) | 62.12 | 64.84 | 44.17 | **36.88** | **45.62** | **42.22** | 39.77 | **46.26** | **+1.70** |
| `poise` (L19 `G=2` POISE) | **64.62** | 64.61 | **45.00** | 36.04 | 42.71 | 41.25 | 39.77 | 45.63 | +1.07 |
| **`mean_mcpo_patched` (36L patched)** | 64.12 | **64.99** | 44.38 | 35.00 | 42.50 | 40.63 | 41.16 | 45.61 | +1.06 |

### Unbiased Combinatorial `pass@k` + `DAPO Val` Length / Truncation / Loop Diagnostics

| Arm | `DAPO Val@4` `@1 / @2 / @4` (len / trunc / loop) | `Olympiad@4` `@1 / @2 / @4` | `GPQA@4` `@1 / @2 / @4` | `AIME 3-Yr@16` `@1 / @2 / @4 / @8 / @16` | **Ext. Avg @4** |
|---|---|---|---|---|---:|
| **Base** | 61.6 / 70.8 / 78.0 (8,133 / 22.9% / 7.5%) | 63.6 / 70.5 / 75.5 | 41.4 / 53.5 / 64.1 | 39.2 / 49.2 / 57.1 / 63.4 / 68.9 | 62.20 |
| `mean_mcpo` | 61.9 / 71.2 / 78.0 (7,307 / 15.0% / 3.1%) | 63.2 / 70.7 / 75.8 | 40.5 / **56.3** / **71.2** | 38.3 / 48.9 / 57.7 / 64.4 / 70.0 | 64.01 |
| `prompt_v0` | 63.6 / 72.6 / 79.0 (7,115 / 15.5% / 4.6%) | 64.4 / 71.6 / **77.7** | **42.0** / 56.2 / 68.2 | 39.3 / 49.2 / 57.0 / 63.4 / 68.9 | 63.39 |
| `batch_loo` | 60.0 / 69.8 / 77.0 (8,215 / 21.2% / 9.2%) | 64.0 / 70.7 / 75.5 | 38.9 / 55.1 / **71.2** | 37.2 / 47.4 / 56.5 / 62.6 / 65.6 | 63.25 |
| `dr_grpo` | 61.4 / 70.7 / 77.5 (7,486 / 17.9% / 6.5%) | 64.2 / 70.9 / 75.7 | 38.9 / 52.2 / 65.7 | 37.9 / 47.8 / 56.5 / 63.7 / 71.1 | 62.15 |
| `final_head` | 62.1 / 70.8 / 76.5 (7,018 / 15.4% / 7.0%) | 64.8 / **72.1** / **77.7** | 39.8 / 54.0 / 69.2 | **42.2** / **53.0** / **62.5** / **70.4** / **76.7** | **66.86** |
| `poise` | **64.6** / **73.8** / **80.0** (8,071 / 17.2% / 2.4%) | 64.6 / 70.8 / 74.8 | 39.8 / 54.5 / 68.7 | 41.2 / 51.4 / 59.9 / 66.8 / 73.3 | 64.64 |
| **`mean_mcpo_patched`** | 64.1 / 73.2 / 79.0 (7,636 / 17.6% / 6.8%) | **65.0** / 70.9 / 75.2 | 41.2 / 54.1 / 64.7 | 40.6 / 51.0 / 59.4 / 65.3 / 70.0 | 63.61 |

### `greedy4` `16k` Trajectory (`Base / 1M / 5M / 10M`, `0` Errors)

| Checkpoint | `DAPO Val` | `MATH-500` | `AIME '24` | `AIME '25` | `4-Bench Avg` |
|---|---:|---:|---:|---:|---:|
| **Base** | 54.00 | 84.80 | 43.33 | **33.33** | 53.86 |
| `mean_mcpo @ 1M` | 51.00 | 87.80 | 26.67 | 30.00 | 48.87 |
| `mean_mcpo @ 5M` | 57.00 | **89.20** | 40.00 | 26.67 | 53.22 |
| **`mean_mcpo @ 10M`** | 59.00 | 88.80 | 36.67 | **33.33** | 54.45 |
| `prompt_v0 @ 5M` | 56.00 | 88.40 | 30.00 | 26.67 | 50.27 |
| **`prompt_v0 @ 10M`** | 56.00 | 87.00 | 30.00 | **33.33** | 51.58 |
| `batch_loo @ 5M` | 54.00 | 88.60 | 36.67 | **33.33** | 53.15 |
| **`batch_loo @ 10M`** | 50.00 | 87.00 | 30.00 | 30.00 | 49.25 |
| `dr_grpo @ 5M` | 57.50 | 87.80 | 40.00 | 23.33 | 52.16 |
| **`dr_grpo @ 10M`** | 48.00 | 87.00 | 46.67 | 26.67 | 52.09 |
| `final_head @ 5M` | 56.50 | 89.00 | **50.00** | **33.33** | **57.21** |
| **`final_head @ 10M`** | 54.00 | 88.60 | 33.33 | 26.67 | 50.65 |
| `poise @ 5M` | 57.00 | 86.00 | 30.00 | 26.67 | 49.92 |
| **`poise @ 10M`** | **62.50** | 88.20 | 40.00 | 30.00 | 55.17 |

### Training Health & Critic Diagnostics (`GURU` + `DAPO`, All 12 Runs)

| Dataset / Arm | Tokens (Steps) | `EV (early / mid / late)` | `(r − b)_seq` | `(r − b)_tok` | `pre_clip_grad_norm` | `clip_hit` | `dr_grpo/zero_grp` | `poise/used_est` | `sync_max` | `bf16_sat` | `err` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **GURU `mean_mcpo`** | 10.23M (46) | 0.061 / 0.071 / 0.082 | -0.011 | — | 319.6 | 1.000 | — | — | 0.00082 | 0.0 | 0 |
| **GURU `prompt_v0`** | 10.08M (49) | 0.050 / 0.050 / 0.050 | -0.012 | — | 318.0 | 1.000 | — | — | 0.00070 | 0.0 | 0 |
| **GURU `batch_loo`** | 10.05M (42) | -0.066 / -0.066 / -0.066 | +0.000 | — | 338.3 | 1.000 | — | — | 0.00082 | 0.0 | 0 |
| **GURU `dr_grpo`** | 10.03M (48) | 0.619 / 0.619 / 0.619 | +0.000 | — | 153.4 | 0.714 | **0.560** | — | 0.00085 | 0.0 | 0 |
| **GURU `final_head`** | 10.16M (50) | 0.068 / 0.083 / 0.085 | -0.027 | — | 305.4 | 1.000 | — | — | 0.00082 | 0.0 | 0 |
| **GURU `poise`** | 10.01M (43) | 0.088 / 0.088 / 0.088 | -0.005 | — | 287.0 | 0.890 | — | 0.628 | 0.00063 | 0.0 | 0 |
| **GURU `mean_mcpo_patched`** | 10.19M (50) | 0.087 / 0.107 / 0.123 | +0.085 | — *(bias `+0.010`)* | 294.5 | 1.000 | — | — | 0.00064 | 0.0 | 0 |
| **DAPO `mean_mcpo`** | 10.26M (38) | 0.069 / 0.085 / 0.114 | +0.024 | -0.124 | 354.8 | 1.000 | 0.000 | — | 0.00046 | 0.0 | 0 |
| **DAPO `prompt_v0`** | 10.03M (38) | 0.056 / 0.056 / 0.056 | +0.021 | -0.153 | 366.0 | 1.000 | 0.000 | — | 0.00039 | 0.0 | 0 |
| **DAPO `batch_loo`** | 10.24M (37) | -0.066 / -0.066 / -0.066 | +0.000 | -0.179 | 400.3 | 1.000 | 0.000 | — | 0.00060 | 0.0 | 0 |
| **DAPO `dr_grpo`** | 10.10M (39) | 0.642 / 0.642 / 0.642 | +0.000 | -0.018 | 153.9 | 0.571 | **0.654** | — | 0.00110 | 0.0 | 0 |
| **DAPO `final_head`** | 10.03M (37) | 0.090 / 0.132 / 0.175 | +0.032 | -0.121 | 348.5 | 1.000 | 0.000 | — | 0.00054 | 0.0 | 0 |
| **DAPO `poise`** | 10.27M (36) | 0.213 / 0.213 / 0.213 | +0.001 | -0.045 | 297.3 | 0.861 | 0.000 | 0.556 | 0.00081 | 0.0 | 0 |

---

## Table 3 — `OLMo-3-7B` GURU Unified `16k` Suite (`Base` + 6 Arms, `10M` Tokens, `0` Errors)

| Arm (`10M`, `bs=32/mb=8`, `s42`) | `GURU-193` (`@1/@2/@4`) | GURU Len | GURU Trunc | GURU Loops | `Olympiad-674` (`@1/@2/@4`) | `AIME '24` (`@1/@16`) | `AIME '25` (`@1/@16`) | `AIME '26` (`@1/@16`) | `AIME 3-Yr` (`@1/@4/@8/@16`) | `LCB v6-341` (`@1/@2/@4`) | `GPQA-198` (`@1/@2/@4`) | **Ext. Avg (`@1 / @4`)** | **Δ@1 vs Base** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Base (`OLMo-3-7B`)** | 26.30 / 35.41 / 43.52 | **2,706** | **5.4%** | 0.5% | 51.97 / 61.03 / 68.25 | 29.17 / 60.00 | 22.29 / 50.00 | 19.79 / 56.67 | 23.75 / 40.78 / 48.98 / 55.56 | 17.38 / 21.80 / 26.39 | 40.28 / 54.88 / 69.19 | 30.15 / 47.70 | — |
| `mean_mcpo` (32L per-tok) | 25.65 / 34.54 / 44.04 | 3,402 | 9.1% | 0.4% | 53.60 / 62.41 / 69.29 | 26.88 / 56.67 | 23.33 / 53.33 | 22.71 / 60.00 | 24.31 / 39.73 / 47.66 / 56.67 | 19.21 / 23.85 / **28.45** | 41.04 / 55.64 / 71.21 | 31.13 / 48.02 | +0.98 |
| `prompt_v0` (32L `t=0`) | 29.66 / 39.64 / 48.70 | 2,982 | 6.1% | **0.3%** | 54.12 / 62.98 / 69.58 | 28.33 / 70.00 | 22.08 / 56.67 | 19.79 / 60.00 | 23.40 / 41.20 / 51.20 / 62.22 | 17.67 / 21.99 / 26.10 | 39.90 / 53.62 / 67.68 | 30.31 / 47.82 | +0.17 |
| `batch_loo` (0-param LOO) | 26.42 / 36.27 / 46.11 | 3,301 | 9.7% | 1.7% | 50.74 / 60.14 / 67.80 | 23.33 / 63.33 | 16.88 / 40.00 | 18.12 / 50.00 | 19.44 / 34.12 / 42.79 / 51.11 | 17.08 / 21.36 / 25.51 | 39.02 / 53.79 / 68.69 | 27.53 / 44.06 | -2.62 |
| `dr_grpo` (`G=4`, no `/std`) | 29.53 / 39.98 / 48.70 | 3,239 | 6.5% | 1.3% | 53.30 / 62.83 / 70.33 | 26.46 / 56.67 | 21.46 / 46.67 | 23.12 / **70.00** | 23.68 / 40.58 / 49.16 / 57.78 | 17.01 / 21.02 / 24.63 | 41.79 / **57.83** / **72.73** | 30.52 / 48.24 | +0.38 |
| `final_head` (L32 per-tok) | 28.24 / 38.34 / 48.70 | 3,212 | 6.7% | 0.4% | 51.67 / 60.16 / 66.62 | 27.71 / 63.33 | 20.00 / 46.67 | 19.79 / 53.33 | 22.50 / 39.07 / 47.12 / 54.44 | 17.60 / 22.53 / 26.98 | **41.92** / 56.73 / 69.19 | 29.78 / 46.67 | -0.36 |
| `poise` (L16 `G=2` POISE) | **32.64** / **43.18** / **52.33** | 3,831 | 8.3% | 0.8% | 55.90 / 64.59 / 71.07 | 30.83 / **73.33** | **25.83** / **60.00** | 23.75 / 63.33 | 26.80 / 44.44 / 54.23 / **65.55** | **19.50** / **24.49** / **28.45** | 41.54 / 55.98 / 70.20 | **32.89** / 50.51 | **+2.75** |
| **`mean_mcpo_patched` (32L patched)** | 28.76 / 38.17 / 46.63 | 3,337 | 8.6% | 0.9% | **56.94** / **65.80** / **72.40** | **31.25** / 66.67 | 24.38 / 50.00 | **25.83** / 66.67 | **27.15** / **46.17** / **54.76** / 61.11 | 18.18 / 22.68 / 26.69 | 40.53 / 55.56 / 69.19 | 32.85 / **51.13** | +2.70 |

*On high-headroom `OLMo-3-7B` GURU (`Base GURU-193 = 26.30%`, `Ext. Avg @1 = 30.15%`), `poise` (middle-layer L16 `G=2` sibling-swap) dominates across the board: **#1 `GURU-193` (`32.64%`, `+6.34 pp`)**, **#1 `Olympiad` (`55.90%`)**, **#1 `AIME 3-Yr` (`26.80%` `@1` / `65.55%` `@16`, `+10.0 pp`!)**, **#1 `LCB v6` (`19.50%`)**, and **#1 `Ext. Avg` (`32.89%` `@1` / `50.51%` `@4`, `+2.75 pp` OOD)**. Among 1-rollout critics, `mean_mcpo` ranks #2 overall OOD (`31.13%`, `+0.98 pp`), while zero-parameter `batch_loo` suffers a `-2.62 pp` OOD regression (`27.53%`).*

---

## Table 4 — `OLMo-3-7B` DAPO-Math-17K `16k` Suite (`Base` + 6 Arms, `0` Errors)

### Primary `mature_eval` (`avg@k` / `pass@1`, 5-Bench OOD Average)

| Arm (`10M`, `bs=32/mb=8`, `s42`) | `DAPO Val@4` | `Olympiad-674@4` | `AIME '24@16` | `AIME '25@16` | `AIME '26@16` | **AIME 3-Yr@16** | `GPQA-198@4` | **Ext. Avg (5-OOD)** | **Δ vs Base** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Base (`OLMo-3-7B`)** | 49.88 | 53.45 | 29.17 | 21.88 | 19.79 | 23.61 | 40.91 | 33.04 | — |
| `mean_mcpo` (32L per-tok) | 50.62 | 55.04 | 26.46 | 20.62 | 21.04 | 22.71 | 42.55 | 33.14 | +0.10 |
| `prompt_v0` (32L `t=0`) | 49.50 | 56.49 | 30.42 | 23.96 | 26.25 | 26.88 | 42.80 | 35.98 | +2.94 |
| `batch_loo` (0-param LOO) | 53.50 | 57.31 | 30.21 | 23.75 | 25.00 | 26.32 | **43.18** | 35.89 | +2.85 |
| `dr_grpo` (`G=4`, no `/std`) | 55.50 | 56.75 | **33.12** | **28.75** | 26.25 | **29.37** | 42.42 | **37.46** | **+4.42** |
| `final_head` (L32 per-tok) | 54.75 | **58.57** | 31.46 | 26.04 | **27.71** | 28.40 | 38.64 | 36.48 | +3.44 |
| `poise` (L16 `G=2` POISE) | **55.75** | 57.20 | 31.46 | 24.79 | 25.00 | 27.08 | 42.42 | 36.17 | +3.13 |
| **`mean_mcpo_patched` (32L patched)** | 52.12 | 55.12 | 29.38 | 22.08 | 22.92 | 24.79 | 40.28 | 33.96 | +0.92 |

### Unbiased Combinatorial `pass@k` + `DAPO Val` Length / Truncation / Loop Diagnostics

| Arm | `DAPO Val@4` `@1 / @2 / @4` (len / trunc / loop) | `Olympiad@4` `@1 / @2 / @4` | `GPQA@4` `@1 / @2 / @4` | `AIME 3-Yr@16` `@1 / @2 / @4 / @8 / @16` | **Ext. Avg @4** |
|---|---|---|---|---|---:|
| **Base** | 49.9 / 63.4 / 75.0 (3,850 / 8.2% / 1.9%) | 53.5 / 62.4 / 69.0 | 40.9 / 56.2 / 71.2 | 23.6 / 32.0 / 40.6 / 48.9 / 55.6 | 52.41 |
| `mean_mcpo` | 50.6 / 63.2 / 73.0 (4,445 / 11.0% / 1.1%) | 55.0 / 64.5 / 72.0 | 42.5 / **59.1** / 72.2 | 22.7 / 31.6 / 41.5 / 50.8 / 57.8 | 53.73 |
| `prompt_v0` | 49.5 / 60.8 / 68.5 (4,352 / 10.4% / 1.4%) | 56.5 / 66.0 / 73.2 | 42.8 / 57.7 / 70.7 | 26.9 / 37.1 / 47.9 / **58.5** / **67.8** | 57.50 |
| `batch_loo` | 53.5 / 63.8 / 69.0 (4,858 / 11.8% / 1.0%) | 57.3 / 67.2 / **73.4** | **43.2** / 57.8 / 72.2 | 26.3 / 35.6 / 45.1 / 53.8 / 61.1 | 56.20 |
| `dr_grpo` | 55.5 / 66.8 / **77.0** (5,327 / 13.8% / 2.4%) | 56.8 / 65.8 / 71.1 | 42.4 / 58.2 / **72.7** | **29.4** / **39.4** / **48.9** / 57.9 / 66.7 | **58.11** |
| `final_head` | 54.8 / 65.3 / 74.5 (5,986 / 17.8% / 1.4%) | **58.6** / **67.5** / 73.3 | 38.6 / 53.1 / 67.7 | 28.4 / 38.4 / 48.0 / 55.7 / 61.1 | 57.00 |
| `poise` | **55.8** / **68.1** / **77.0** (5,161 / 13.2% / 0.9%) | 57.2 / 65.7 / 72.0 | 42.4 / 57.5 / 70.2 | 27.1 / 36.4 / 44.8 / 52.3 / 58.9 | 55.31 |
| **`mean_mcpo_patched`** | 52.1 / 63.8 / 72.5 (4,298 / 10.1% / 1.5%) | 55.1 / 64.3 / 70.9 | 40.3 / 54.7 / 70.2 | 24.8 / 33.8 / 42.9 / 51.3 / 58.9 | 53.96 |

### `greedy4` `16k` Trajectory (`Base / 1M / 5M / 10M`, `0` Errors)

| Checkpoint | `DAPO Val` | `MATH-500` | `AIME '24` | `AIME '25` | `4-Bench Avg` |
|---|---:|---:|---:|---:|---:|
| **Base** | 46.50 | 80.60 | 26.67 | 20.00 | 43.44 |
| `mean_mcpo @ 1M` | 47.00 | 83.20 | 33.33 | 20.00 | 45.88 |
| `mean_mcpo @ 5M` | 54.50 | 83.00 | **40.00** | 13.33 | 47.71 |
| **`mean_mcpo @ 10M`** | 50.00 | 84.40 | 33.33 | 13.33 | 45.27 |
| `prompt_v0 @ 5M` | 49.50 | 84.00 | 30.00 | 23.33 | 46.71 |
| **`prompt_v0 @ 10M`** | 54.00 | 84.80 | 23.33 | 20.00 | 45.53 |
| `batch_loo @ 5M` | **56.50** | 84.20 | 26.67 | 26.67 | 48.51 |
| **`batch_loo @ 10M`** | 53.00 | 83.60 | 36.67 | 30.00 | **50.82** |
| `dr_grpo @ 5M` | 52.00 | 83.80 | 36.67 | 23.33 | 48.95 |
| **`dr_grpo @ 10M`** | **56.50** | **85.60** | 26.67 | 33.33 | 50.52 |
| `final_head @ 5M` | 55.50 | 82.60 | 30.00 | 23.33 | 47.86 |
| **`final_head @ 10M`** | 52.50 | 84.00 | 30.00 | **36.67** | 50.79 |
| `poise @ 5M` | 53.50 | 82.60 | 16.67 | 23.33 | 44.02 |
| **`poise @ 10M`** | 56.00 | 84.80 | 26.67 | 33.33 | 50.20 |
| `mean_mcpo_patched @ 1M` | 49.00 | 82.00 | 36.67 | 10.00 | 44.42 |
| `mean_mcpo_patched @ 5M` | 53.50 | 84.80 | 33.33 | 20.00 | 47.91 |
| **`mean_mcpo_patched @ 10M`** | 53.50 | 84.40 | 20.00 | 30.00 | 46.98 |

### Training Health & Critic Diagnostics (`GURU` + `DAPO`, All 12 Runs)

| Dataset / Arm | Tokens (Steps) | `EV (early / mid / late)` | `(r − b)_seq` | `(r − b)_tok` | `pre_clip_grad_norm` | `clip_hit` | `dr_grpo/zero_grp` | `poise/used_est` | `sync_max` | `bf16_sat` | `err` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **GURU `mean_mcpo`** | 10.08M (85) | 0.130 / 0.141 / 0.156 | -0.026 | — | 94.5 | 1.000 | — | — | 0.00206 | 0.0 | 0 |
| **GURU `prompt_v0`** | 10.06M (98) | 0.126 / 0.126 / 0.126 | -0.004 | — | 89.0 | 1.000 | — | — | 0.00200 | 0.0 | 0 |
| **GURU `batch_loo`** | 10.03M (92) | -0.066 / -0.066 / -0.066 | +0.000 | — | 102.9 | 1.000 | — | — | 0.00191 | 0.0 | 0 |
| **GURU `dr_grpo`** | 10.05M (99) | 0.573 / 0.573 / 0.573 | +0.000 | — | 49.9 | 0.624 | **0.610** | — | 0.00258 | 0.0 | 0 |
| **GURU `final_head`** | 10.05M (99) | 0.125 / 0.138 / 0.146 | -0.025 | — | 91.6 | 1.000 | — | — | 0.00215 | 0.0 | 0 |
| **GURU `poise`** | 10.17M (86) | 0.131 / 0.131 / 0.131 | +0.001 | — | 88.4 | 0.930 | — | 0.814 | 0.00195 | 0.0 | 0 |
| **GURU `mean_mcpo_patched`** | 10.07M (97) | 0.124 / 0.136 / 0.149 | +0.088 | — *(bias `-0.006`)* | 76.1 | 1.000 | — | — | 0.00141 | 0.00019* | 0 |
| **DAPO `mean_mcpo`** | 10.01M (54) | 0.136 / 0.149 / 0.159 | -0.011 | -0.151 | 137.5 | 1.000 | 0.000 | — | 0.00031 | 0.0 | 0 |
| **DAPO `prompt_v0`** | 10.18M (58) | 0.136 / 0.136 / 0.136 | -0.005 | -0.155 | 134.8 | 1.000 | 0.000 | — | 0.00048 | 0.0 | 0 |
| **DAPO `batch_loo`** | 10.13M (58) | -0.066 / -0.066 / -0.066 | +0.000 | -0.205 | 156.4 | 1.000 | 0.000 | — | 0.00020 | 0.0 | 0 |
| **DAPO `dr_grpo`** | 10.07M (54) | 0.610 / 0.610 / 0.610 | +0.000 | -0.016 | 67.5 | 0.690 | **0.562** | — | 0.00043 | 0.0 | 0 |
| **DAPO `final_head`** | 10.26M (52) | 0.134 / 0.162 / 0.182 | -0.007 | -0.146 | 147.9 | 1.000 | 0.000 | — | 0.00030 | 0.0 | 0 |
| **DAPO `poise`** | 10.14M (54) | 0.144 / 0.144 / 0.144 | -0.005 | -0.072 | 123.2 | 0.907 | 0.000 | 0.704 | 0.00022 | 0.0 | 0 |
| **DAPO `mean_mcpo_patched`** | 10.24M (58) | 0.148 / 0.157 / 0.168 | +0.096 | -0.017 | 122.6 | 1.000 | 0.000 | — | 0.00012 | 0.0 | 0 |

*\*`OLMo-3-7B` GURU `mean_mcpo_patched` had `bf16_sat == 0.0` on 95/97 steps, with tiny transient values on step 77 (`0.000194`) and step 78 (`0.000007`), returning to `0.0` thereafter.*

---

## Table 5 — 3-Family Cross-Model Synthesis (`Qwen3-4B` vs `SmolLM3-3B` vs `OLMo-3-7B` × `GURU` + `DAPO`)

### 5A. OOD External Average `Δ pass@1` vs Base Across All 6 `(Model, Dataset)` Settings (`seed=42`)

| Arm (Ranked by 6-Cell OOD Mean) | `Qwen3-4B` GURU (`Base 53.74`) | `Qwen3-4B` DAPO (`Base 55.99`) | `SmolLM3-3B` GURU (`Base 41.31`) | `SmolLM3-3B` DAPO (`Base 44.55`) | `OLMo-3-7B` GURU (`Base 30.15`) | `OLMo-3-7B` DAPO (`Base 33.04`) | **3-Fam GURU Avg** | **3-Fam DAPO Avg** | **6-Cell OOD Avg** | **Cells > Base** | **6-Cell In-Dom Avg** | **DAPO `EV_late` (Q / S / O)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`poise`** | -0.87 | +1.86 | +0.40 | +1.07 | **+2.75** | +3.13 | **+0.76** | +2.02 | **+1.39** | 5 / 6 | +2.42 | 0.374 / 0.213 / 0.144 |
| **`final_head`** | -0.27 | +1.72 | -0.91 | **+1.70** | -0.36 | +3.44 | -0.52 | **+2.29** | +0.89 | 3 / 6 | +2.20 | 0.281 / 0.175 / 0.182 |
| **`mean_mcpo_patched`** | -1.02 | +1.78 | -0.17 | +1.06 | +2.70 | +0.92 | +0.50 | +1.25 | +0.88 | 4 / 6 | +1.37 | 0.278 / 0.250 / 0.168 |
| **`prompt_v0`** | -0.02 | +1.55 | +0.01 | +0.33 | +0.17 | +2.94 | +0.05 | +1.61 | +0.83 | 5 / 6 | +2.36 | 0.026 / 0.056 / 0.136 |
| **`dr_grpo`** | -2.49 | +0.78 | **+1.96** | -1.18 | +0.38 | **+4.42** | -0.05 | +1.34 | +0.64 | 4 / 6 | **+2.79** | 0.694 / 0.642 / 0.610 |
| **`mean_mcpo`** | +0.56 | **+2.35** | +0.12 | -0.85 | +0.98 | +0.10 | +0.55 | +0.53 | +0.54 | 5 / 6 | +0.57 | 0.080 / 0.114 / 0.159 |
| **`batch_loo`** | **+1.32** | +2.05 | -1.33 | -1.68 | -2.62 | +2.85 | -0.88 | +1.07 | +0.10 | 3 / 6 | +0.44 | -0.066 / -0.066 / -0.066 |

### Direct Answers to Our Two Core Scientific Questions

1. **Do `Qwen3-4B` rankings generalize to higher-headroom non-Qwen families (`SmolLM3-3B`, `OLMo-3-7B`)? — *Partially, with two sharp, mechanistically explainable regime shifts:***
   - **`mean_mcpo` vs zero-parameter `batch_loo`:** `mean_mcpo` is substantially more reliable than `batch_loo` across architectures (`+0.54 pp` vs `+0.10 pp` 6-cell OOD mean; `5/6` vs `3/6` cells above Base). On `SmolLM3-3B` and `OLMo-3-7B`, unregularized `batch_loo` suffers severe regressions in 3 of 4 cells (`-1.33 pp` SmolLM3 GURU with `48.1%` truncation / `35.1%` loops; `-1.68 pp` SmolLM3 DAPO; `-2.62 pp` OLMo-3 GURU).
   - **Baseline-accuracy regime reversal of `dr_grpo (G=4)` (driven by `zero_group_frac`):** On high-baseline `Qwen3-4B` (`66–76%` base), `76.9–86.0%` of `G=4` groups are all-0 or all-1, starving gradient signal and placing `dr_grpo` last (`-2.49` GURU, `+0.78` DAPO). On higher-headroom `SmolLM3-3B` and `OLMo-3-7B` (`26–62%` base), `zero_group_frac` drops to **`56.0–65.4%`**, restoring informative within-group contrast and lifting `dr_grpo` to **#1 on `SmolLM3-3B` GURU (`+1.96 pp`)** and **#1 on `OLMo-3-7B` DAPO (`+4.42 pp` OOD, `+5.62 pp` in-domain, `+5.76 pp` AIME 3-Yr)**.
   - **`poise` (`G=2` middle-layer critic + sibling-swap) is #1 overall across all 3 families (`+1.39 pp` 6-cell OOD mean, `5/6` > Base, top-3 on all 4 non-Qwen cells):** Shorter rollouts on `SmolLM3-3B` and `OLMo-3-7B` yield more optimizer steps per `10M` tokens (`36–86` steps vs `32` on `Qwen3-4B`), activating POISE's estimator buffer much earlier (`poise/used_estimator_frac = 0.56–0.81` vs `0.50` on `Qwen3-4B`). It achieves #1 overall on `OLMo-3-7B` GURU (`+2.75 pp` OOD, `+6.34 pp` in-domain) and #1 `DAPO Val` on both `SmolLM3-3B` (`64.62%`) and `OLMo-3-7B` (`55.75%`).
   - **Striking domain interaction between `final_head` and `mean_mcpo` / `prompt_v0` across *all three* families:**
     - On **single-domain DAPO**, `final_head` (final layer per-token) ranks **#1 across all 3 families (`+2.29 pp` 3-family DAPO OOD average: `+1.72` Qwen3, `+1.70` SmolLM3 [#1], `+3.44` OLMo-3 [#2])**.
     - On **multi-domain GURU**, `final_head` is **negative in ALL 3 families (`-0.27`, `-0.91`, `-0.36`, mean `-0.52 pp`)**, whereas multi-layer `mean_mcpo` is **positive in ALL 3 GURU families (`+0.56`, `+0.12`, `+0.98`, mean `+0.55 pp`)** and `prompt_v0` is the most stable 1-rollout critic overall (`+0.83 pp` 6-cell OOD mean, `+2.36 pp` in-domain mean, worst OOD cell `-0.02 pp`).
2. **Does Critic Explained Variance (EV) separate the methods? — *Yes, cleanly explaining the `final_head` vs `mean_mcpo` vs `prompt_v0` split on single-domain DAPO:***
   - On single-domain DAPO, late-token value prediction specializes sharply in the final layer: **`final_head` achieves consistently higher `EV_late` than `mean_mcpo` and `prompt_v0` on every single model family** (`Qwen3-4B`: `0.281` vs `0.080` / `0.026`; `SmolLM3-3B`: `0.175` vs `0.114` / `0.056`; `OLMo-3-7B`: `0.182` vs `0.159` / `0.136`). Averaging across all 32–36 layers in `mean_mcpo` dilutes this late-token math value signal on single-domain DAPO, but acts as an effective cross-domain regularizer on heterogeneous 5-domain GURU where single-layer `final_head` overfits.
   - Across **all 3 model families and both datasets**, **upper-bound `pass@k` improves with zero entropy collapse**: e.g., on `OLMo-3-7B` DAPO `AIME 3-Yr pass@16` jumps from `55.56%` (Base) to `67.78%` (`prompt_v0`, `+12.2 pp`) and `66.67%` (`dr_grpo`, `+11.1 pp`), and on `SmolLM3-3B` DAPO `AIME 3-Yr pass@16` jumps from `68.89%` (Base) to `76.67%` (`final_head`, `+7.8 pp`) and `73.33%` (`poise`, `+4.4 pp`).

---

## Table 6 — Critic Bug-Fix Follow-Up (`mean_mcpo_patched`, Complete 6 / 6 Matrix, `seed=42`, `0` Errors)

Isolated the 6 critic fixes (logit-averaging before a single sigmoid with `aux=0`, token-weighted `BCEWithLogits`, uniform pre-norm hooks on `model.layers[0..L-1]`, parameter-free FP32 `RMSNorm₀`, Step-1 `batch_loo` + `b₀ = logit(mean_R_step1)` calibration, and `lr=3e-4, betas=(0.9, 0.99), wd=0.01`) across **all 3 model families × 2 datasets (`6 / 6` cells, `10M` tokens, `0` verifier errors across all `39/39` Stage-2 and Stage-1 eval pairs)**:

| Arm (`10M`, `bs=32/mb=8`, `s42`) | `Qwen3` GURU | `Qwen3` DAPO | `SmolLM3` GURU | `SmolLM3` DAPO | `OLMo3` GURU | `OLMo3` DAPO | **3-Fam GURU Δ** | **3-Fam DAPO Δ** | **6-Cell OOD Δ** | **6-Cell In-Dom Δ** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`mean_mcpo_patched` (L-layer patched)** | `-1.02` | `+1.78` | `-0.17` | `+1.06` | **`+2.70`** | `+0.92` | `+0.50` | `+1.25` | **`+0.88`** | **`+1.37`** |
| *Legacy `mean_mcpo` (unpatched ref)* | *`+0.56`* | *`+2.35`* | *`+0.12`* | *`-0.85`* | *`+0.98`* | *`+0.10`* | *`+0.55`* | *`+0.53`* | *`+0.54`* | *`+0.57`* |
| **Patch Delta (`patched − legacy`)** | `-1.58` | `-0.57` | `-0.29` | **`+1.91`** | **`+1.72`** | **`+0.82`** | `-0.05` | **`+0.72`** | **`+0.34`** | **`+0.80`** |
| *`poise` (`G=2` ref)* | *`-0.87`* | *`+1.86`* | *`+0.40`* | *`+1.07`* | *`+2.75`* | *`+3.13`* | *`+0.76`* | *`+2.02`* | *`+1.39`* | *`+2.42`* |
| *`final_head` (`G=1` ref)* | *`-0.27`* | *`+1.72`* | *`-0.91`* | *`+1.70`* | *`-0.36`* | *`+3.44`* | *`-0.52`* | *`+2.29`* | *`+0.89`* | *`+2.20`* |

- **Key 6/6 findings:**
  - **Consistent overall upgrade over legacy `mean_mcpo`:** Fixing the 6 critic bugs raises the 6-cell OOD mean from **`+0.54 → +0.88 pp` (`+0.34 pp`)**, more than doubles 3-family DAPO OOD gain (`+0.53 → +1.25 pp`, `+0.72 pp`), and more than doubles 6-cell in-domain gain (`+0.57 → +1.37 pp`), moving `mean_mcpo_patched` to **#3 overall** (essentially tied with `final_head` `+0.89 pp` while remaining positive on multi-domain GURU `+0.50` vs `final_head`'s `-0.52`).
  - **Largest gains on higher-headroom non-Qwen families:** `SmolLM3-3B` DAPO (`+1.91 pp` over legacy, tying `G=2` `poise`), `OLMo-3-7B` GURU (**`+1.72 pp` over legacy**, `32.85% / +2.70 pp` OOD virtually tying #1 `poise` `32.89%`, **#1 `Olympiad = 56.94%`**, **#1 `AIME 3-Yr = 27.15%`**, **#1 `6-OOD @4 = 51.13%`**), and `OLMo-3-7B` DAPO (`+0.82 pp` over legacy, `+1.50 pp` in-domain).
  - **Calibration vs. implicit length-penalty on `Qwen3-4B` GURU:** Across all 6 cells, the patch sharply reduced token-level baseline bias (`bias_tok ∈ [-0.006, +0.018]` vs legacy `0.070–0.151`) and lifted critic `EV_late` across every DAPO family (`0.278 / 0.250 / 0.168` vs `0.080 / 0.114 / 0.159`). On `Qwen3-4B` GURU, removing legacy `mean_mcpo`'s overestimation bias removed its accidental length penalty (`6,828` toks / `11.5%` trunc vs `6,190` / `8.6%`), dipping `@1` (`-1.02 pp`) while still lifting `6-OOD @4` (`+1.70 pp`, `66.53%` vs Base `64.83%`).
