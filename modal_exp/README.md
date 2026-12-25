# `modal_exp/` — MLC-PPO 16k Thinking-ON Experiment Suite (`GURU` + `DAPO-Math-17K`)

Self-contained RLVR training and full-horizon `16k` evaluation suite (zero changes to upstream repository files).

## GitHub & Hugging Face Identity (Commits & Uploads)

Use this identity for all Git commits/pushes and Hugging Face uploads on this branch:
- **GitHub & Hugging Face username:** `thepushkarp`
- **Email:** `thepushkarp@gmail.com`
- **GitHub push target:** `https://github.com/thepushkarp/MLC-PPO` (branch `exp/dapo-mlc-ppo`)
- **Hugging Face upload target:** [`thepushkarp/MLC-PPO-DAPO-GURU-checkpoints`](https://huggingface.co/thepushkarp/MLC-PPO-DAPO-GURU-checkpoints) *(private model repo)*

```bash
git config user.name "thepushkarp"
git config user.email "thepushkarp@gmail.com"
```

## Hugging Face Checkpoint & Eval Directory Convention

**Do not commit model weights to GitHub.** Every upload to [`thepushkarp/MLC-PPO-DAPO-GURU-checkpoints`](https://huggingface.co/thepushkarp/MLC-PPO-DAPO-GURU-checkpoints) must follow this canonical layout:

```text
thepushkarp/MLC-PPO-DAPO-GURU-checkpoints/
├── README.md                                  # Master index & convention
├── manifests/
│   ├── guru_qwen3-4b-thinking.json            # SHA-256 + metadata for GURU adapters
│   └── dapo-math-17k_qwen3-4b-thinking.json   # SHA-256 + metadata for DAPO adapters
├── checkpoints/
│   └── <dataset>/<model-variant>/<method>_bs<B>_s<seed>/
│       ├── metrics.jsonl                      # Per-step training log
│       ├── tok_1M/                            # (Optional milestone) PEFT LoRA + tokenizer (NO train_state.pt)
│       ├── tok_5M/                            # (Optional milestone) PEFT LoRA + tokenizer (NO train_state.pt)
│       └── final/                             # Final 10M-token PEFT LoRA + tokenizer (NO train_state.pt)
└── evals/
    ├── guru/unified_16k/                      # GURU 16k summary.json, scored.jsonl, u16k_pass_at_k.json
    └── dapo-math-17k/mature_16k/              # DAPO 16k stage summaries, summary.json, *_scored.jsonl
```

### Naming Rules
- **`<dataset>`:** `guru` or `dapo-math-17k`
- **`<model-variant>`:** `qwen3-4b-thinking` (or `qwen3-4b-base` if thinking OFF)
- **`<method>_bs<B>_s<seed>`:** e.g. `mean_mcpo_bs32_s42`, `prompt_v0_bs32_s42`, `batch_loo_bs32_s42`, `dr_grpo_bs32_s42`, `final_head_bs32_s42`, `poise_l19_bs32_s42`, `l19_v0_bs32_s42`
- **Exclude optimizer states:** Always pass `--exclude "train_state.pt"` (each `train_state.pt` is `~777 MiB` and not needed for evaluation/inference; the PEFT adapter + tokenizer is `~268 MiB`).

### Upload Commands

```bash
# Authenticate (write token for `thepushkarp`, or export HF_TOKEN=...)
hf auth login --token "$HF_TOKEN"

# Example 1: Upload GURU Part A add-on (`dr_grpo`, s42)
hf upload thepushkarp/MLC-PPO-DAPO-GURU-checkpoints \
  ./runs/step5_dr_grpo_10m_bs32_s42/final \
  checkpoints/guru/qwen3-4b-thinking/dr_grpo_bs32_s42/final \
  --type model --exclude "train_state.pt" \
  --commit-message "Add guru/qwen3-4b-thinking/dr_grpo_bs32_s42 final"

hf upload thepushkarp/MLC-PPO-DAPO-GURU-checkpoints \
  ./runs/step5_dr_grpo_10m_bs32_s42/metrics.jsonl \
  checkpoints/guru/qwen3-4b-thinking/dr_grpo_bs32_s42/metrics.jsonl \
  --type model --commit-message "Add guru dr_grpo_bs32_s42 metrics.jsonl"

# Example 2: Upload a DAPO arm (final + milestones + metrics)
hf upload thepushkarp/MLC-PPO-DAPO-GURU-checkpoints \
  ./runs/dapo_think_<method>_10m_bs32_mb8_s42 \
  checkpoints/dapo-math-17k/qwen3-4b-thinking/<method>_bs32_s42 \
  --type model --exclude "**/train_state.pt" --exclude "latest/**" \
  --commit-message "Add dapo-math-17k/qwen3-4b-thinking/<method>_bs32_s42"

# Example 3: Upload DAPO 16k eval outputs
hf upload thepushkarp/MLC-PPO-DAPO-GURU-checkpoints \
  ./evals/dapo_17k \
  evals/dapo-math-17k/mature_16k \
  --type model --commit-message "Add dapo-math-17k mature_16k evals"
```

## Key Files

- [`CROSS_MODEL_HANDOFF.md`](./CROSS_MODEL_HANDOFF.md) — Cross-model Slurm B200 runbook & quick-start prompt for `SmolLM3-3B` + `OLMo-3-7B` across `GURU` and `DAPO-Math-17K` (`16k`, thinking ON, Core 6 arms).
- [`DAPO_RESULTS.md`](./DAPO_RESULTS.md) — Completed `Qwen3-4B` `16k` thinking-ON results across `GURU` (10 arms) and `DAPO-Math-17K` (6 arms + Base).
- [`DAPO_HANDOFF.md`](./DAPO_HANDOFF.md) — Original `Qwen3-4B` execution runbook & quick-start prompt.
- [`slurm/models.py`](./slurm/models.py) — Pinned multi-model registry (`qwen3_4b`, `smollm3_3b`, `olmo3_7b`), stop-token resolver, and chat-template sanitizer.
- [`train_dapo.py`](./train_dapo.py) — `DAPO-Math-17K` trainer (`mean_mcpo`, `prompt_v0`, `batch_loo`, `dr_grpo`, `final_head`, `poise_l19`), `greedy4` (`1M/5M/10M`) + `mature_eval` (`16k`, unbiased `pass@k`).
- [`train_guru.py`](./train_guru.py) — `GURU` trainer supporting all critics including `--critic dr_grpo` (`G=4`) and `--critic l19_v0`.
- [`eval_unified_16k.py`](./eval_unified_16k.py) — Unified 7-benchmark `16k` evaluator (`GURU-193`, `Olympiad-674`, `AIME '24/'25/'26`, `LCB v6`, `GPQA-198`) with unbiased combinatorial `pass@k`.
- [`step1_verify.py`](./step1_verify.py) & [`common.py`](./common.py) — Pinned GURU split prep, loop detector, and verification helpers.
