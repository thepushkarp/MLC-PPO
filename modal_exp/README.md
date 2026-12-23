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

## Where to Upload Trained Checkpoints & Eval Artifacts

**Do not commit model weights to GitHub.** Upload all trained LoRA adapters (`final`, `tok_5M`, `tok_1M`) and `16k` eval artifacts (`summary.json`, `*_scored.jsonl`) to our **private Hugging Face Hub repository**:

- **Hugging Face Repo:** [`thepushkarp/MLC-PPO-DAPO-GURU-checkpoints`](https://huggingface.co/thepushkarp/MLC-PPO-DAPO-GURU-checkpoints) *(private model repo)*

```bash
# Authenticate (write token for `thepushkarp`)
hf auth login   # or export HF_TOKEN=...

# Upload a trained LoRA adapter
hf upload thepushkarp/MLC-PPO-DAPO-GURU-checkpoints \
  ./runs/<run_name>/final adapters/<run_name>/final \
  --type model --commit-message "Add <run_name> final adapter"

# Upload eval summaries and scored.jsonl
hf upload thepushkarp/MLC-PPO-DAPO-GURU-checkpoints \
  ./evals evals \
  --type model --commit-message "Add 16k eval summaries and scored.jsonl"
```

## Key Files

- [`DAPO_HANDOFF.md`](./DAPO_HANDOFF.md) — Full execution runbook & quick-start agent prompt for Part A (GURU `dr_grpo` `16k` add-on) + Part B (`DAPO-Math-17K` 6-arm `16k` thinking-ON suite).
- [`train_dapo.py`](./train_dapo.py) — `DAPO-Math-17K` trainer (`mean_mcpo`, `prompt_v0`, `batch_loo`, `dr_grpo`, `final_head`, `poise_l19`), `greedy4` (`1M/5M/10M`) + `mature_eval` (`16k`, unbiased `pass@k`).
- [`train_guru.py`](./train_guru.py) — `GURU` trainer supporting all critics including `--critic dr_grpo` (`G=4`) and `--critic l19_v0`.
- [`eval_unified_16k.py`](./eval_unified_16k.py) — Unified 7-benchmark `16k` evaluator (`GURU-193`, `Olympiad-674`, `AIME '24/'25/'26`, `LCB v6`, `GPQA-198`) with unbiased combinatorial `pass@k`.
- [`step1_verify.py`](./step1_verify.py) & [`common.py`](./common.py) — Pinned GURU split prep, loop detector, and verification helpers.
