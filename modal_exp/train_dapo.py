"""Self-contained Modal B200 RLVR Trainer + Evaluator for DAPO-Math-17K (MLC-PPO / Mean MCPO).

Primary protocol (default: `--thinking`):
  - `Qwen/Qwen3-4B` (rev `1cfa9a720891`, thinking ON, `B200 + EAGLE-3`, `16k` cap, `bs=32 / mb=8`, `seed=42`)
  - Exact apples-to-apples parity with our GURU `Qwen3-4B` study (only swapping dataset -> `DAPO-Math-17k`)
  - Also retains `--no-thinking` (`Qwen/Qwen3-4B-Base`) support if ever needed later.

Supports all critic/baseline arms through ONE clean code path:
  --critic {mean_mcpo, prompt_v0, final_head, l19_mlp, l19_v0, batch_loo, dr_grpo}

Features:
  - Pinned `BytedTsinghua-SIA/DAPO-Math-17k@65877096c24f`, exact dedup vs MATH-500/AIME'24/'25, split_seed=42
  - Exact `trl_math` verifier (`math-verify==0.9.0`, `latex2sympy2-extended==1.11.0`, `antlr4-python3-runtime==4.13.2`)
    running inside network-blocked gVisor CPU workers (strips `<think>...</think>` in thinking mode)
  - Warm in-process vLLM 0.17.1 + EAGLE-3 + LoRA hot-swap + exact weight-sync ratio guard
  - Checkpoint milestones at `1M` (`tok_1M`), `5M` (`tok_5M`), `10M` (`final`) + preemption auto-resume (`latest`)
  - Matched-denominator reward vs baseline diagnostics (`seq_mean` and `tok_mean`) + EV thirds + pre-clip grad norm
  - Fast merged-LoRA B200 evaluator (`max_num_seqs=256`, `2 CPU / 32 GB RAM`) running all benchmarks in 1 container
  - Detached cloud orchestrators (`--mode stage0`, `--mode stage1`, `--mode stage2`, `--mode single`)
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import time
import unicodedata
from pathlib import Path
from typing import Any

import modal

from modal_exp.common import (
    POISE_REPO_REV,
    POISE_REPO_URL,
    QWEN3_4B_MODEL,
    QWEN3_4B_REV,
    VOLUME_NAME,
    WANDB_PROJECT,
    detect_repetition_loop,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

# Pinned revisions matching Tanmay's upstream/main DAPO_Qwen3_4B_Base campaign
QWEN3_4B_BASE_MODEL = "Qwen/Qwen3-4B-Base"
QWEN3_4B_BASE_REV = "906bfd4b4dc7f14ee4320094d8b41684abff8539"
DAPO_DATASET = "BytedTsinghua-SIA/DAPO-Math-17k"
DAPO_DATASET_REV = "65877096c24ffa7abc4e4fa5edb95cf3413a5674"
QWEN3_EAGLE3_MODEL = "AngelSlim/Qwen3-4B_eagle3"
QWEN3_EOS_ID = 151645

DAPO_DATA_DIR = Path("/vol/dapo_17k_data")

app = modal.App("mlc-ppo-train-dapo")
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
wandb_secret = modal.Secret.from_name("wandb-secret")
hf_secret = modal.Secret.from_name("huggingface-secret")

# 1. Unified B200 training & fast merged-LoRA eval image (CUDA 12.8 devel + vLLM 0.17.1 + official holi-lab/POISE)
gpu_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "build-essential")
    .run_commands(
        f"git clone {POISE_REPO_URL} /opt/poise && git -C /opt/poise checkout {POISE_REPO_REV}",
        "pip install --no-cache-dir vllm==0.17.1",
        "pip install --no-cache-dir peft>=0.14.0 accelerate>=1.2.0 wandb>=0.19.0 scikit-learn>=1.5.0 joblib>=1.4.0 huggingface-hub>=0.29.0",
    )
    .add_local_dir(str(REPO_ROOT / "modal_exp"), remote_path="/opt/repo/modal_exp", copy=True)
    .add_local_file(str(REPO_ROOT / "mlcppo.py"), remote_path="/opt/repo/mlcppo.py", copy=True)
    .env({
        "CUDA_HOME": "/usr/local/cuda",
        "PYTHONPATH": "/opt/repo:/opt/poise/src",
        "TOKENIZERS_PARALLELISM": "false",
        "VLLM_NO_USAGE_STATS": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    })
)

# 2. Network-blocked gVisor CPU math verifier image (exact pinned trl_math versions)
verifier_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "math-verify==0.9.0",
        "latex2sympy2-extended==1.11.0",
        "antlr4-python3-runtime==4.13.2",
        "sympy>=1.13",
    )
    .add_local_dir(str(REPO_ROOT / "modal_exp"), remote_path="/opt/repo/modal_exp", copy=True)
    .env({"PYTHONPATH": "/opt/repo"})
)

# 3. CPU prep & detached cloud orchestrator image
prep_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "datasets>=3.0.0",
        "huggingface-hub>=0.29.0",
        "math-verify==0.9.0",
        "latex2sympy2-extended==1.11.0",
        "antlr4-python3-runtime==4.13.2",
        "sympy>=1.13",
        "wandb>=0.19.0",
    )
    .add_local_dir(str(REPO_ROOT / "modal_exp"), remote_path="/opt/repo/modal_exp", copy=True)
    .env({"PYTHONPATH": "/opt/repo"})
)


# ---------------------------------------------------------------------------
# Pure Helpers (unit-testable locally without Modal / GPU)
# ---------------------------------------------------------------------------

def norm_problem(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s).strip()).casefold()


def strip_dapo_wrapper(s: str) -> str:
    """Exact problem extractor from Tanmay's `viability_prepare.py`."""
    prefix = (
        "Solve the following math problem step by step. "
        "The last line of your response should be of the form Answer: $Answer (without quotes) "
        "where $Answer is the answer to the problem.\n\n"
    )
    text = s[len(prefix) :].strip() if s.startswith(prefix) else s.strip()
    return re.sub(r'\s*Remember to put your answer on its own line after "Answer:"\.\s*$', "", text).strip()


def format_base_math_prompt(problem: str) -> str:
    """Exact prompt format from Tanmay's `base_experiment/prompt.py` for Qwen3-4B-Base."""
    suffix = "\n\nSolve step by step and put your final answer in \\boxed{...}."
    text = problem[:-len(suffix)] if problem.endswith(suffix) else problem
    return text.rstrip() + "\n\nLet's think step by step and output the final answer within \\boxed{}.\n"


def format_thinking_math_messages(problem: str) -> list[dict[str, str]]:
    """Standard Qwen3 thinking-mode prompt matching our Unified 16k suite."""
    return [
        {
            "role": "user",
            "content": problem.strip() + "\nPlease reason step by step, and put your final answer within \\boxed{}.",
        }
    ]


def grade_trl_math_single(response: str, gold: str, strip_think: bool = False) -> tuple[float, str | None]:
    """Exact `experiment2/reward.py` TRL-compatible math-verify grader."""
    from latex2sympy2_extended import NormalizationConfig
    from math_verify import LatexExtractionConfig, parse, verify

    pred_cfg = [
        LatexExtractionConfig(
            normalization_config=NormalizationConfig(
                nits=False,
                malformed_operators=False,
                basic_latex=True,
                boxed="all",
                units=True,
            ),
            boxed_match_priority=0,
            try_extract_without_anchor=False,
        )
    ]
    text = response
    if strip_think:
        if "</think>" in text:
            text = text.rsplit("</think>", 1)[-1]
        elif "<think>" in text:
            return 0.0, None
    try:
        g_str = str(gold).strip()
        fmt_gold = (
            g_str
            if (not g_str or g_str.startswith(("$", r"\[", r"\(")) or r"\boxed" in g_str)
            else f"${g_str}$"
        )
        parsed_gold = parse(fmt_gold, extraction_mode="first_match") or parse(g_str, extraction_mode="first_match")
        if not parsed_gold:
            return 0.0, f"Unparseable gold: {gold!r}"
        parsed_resp = parse(text, extraction_config=pred_cfg, extraction_mode="first_match")
        return float(verify(parsed_gold, parsed_resp)), None
    except Exception as exc:
        return 0.0, f"{type(exc).__name__}: {exc}"


def compute_batch_loo_baselines(rewards: list[float]) -> list[float]:
    n = len(rewards)
    if n < 2:
        return [0.0] * n
    tot = sum(rewards)
    return [(tot - r) / (n - 1) for r in rewards]


def compute_dr_grpo_baselines(rewards: list[float], group_size: int) -> tuple[list[float], float]:
    """Group-relative mean baseline with NO / std division (exact Dr. GRPO)."""
    assert len(rewards) % group_size == 0
    baselines: list[float] = []
    zero_groups = 0
    n_groups = len(rewards) // group_size
    for g in range(n_groups):
        chunk = rewards[g * group_size : (g + 1) * group_size]
        mu = sum(chunk) / group_size
        if max(chunk) - min(chunk) < 1e-8:
            zero_groups += 1
        baselines.extend([mu] * group_size)
    return baselines, zero_groups / max(1, n_groups)


def critic_loss_bce(baseline, head_values, returns, mask, auxiliary_weight: float):
    """Exact Tanmay `seq_mean` BCE critic loss in FP32."""
    import torch
    import torch.nn.functional as F

    eps = 1e-6
    with torch.autocast(device_type="cuda", enabled=False):
        b = baseline.float().clamp(eps, 1.0 - eps)
        hv = head_values.float().clamp(eps, 1.0 - eps)
        r = returns.float().clamp(0.0, 1.0)
        targets = r.unsqueeze(-1).expand_as(b)
        head_targets = r[:, None, None].expand_as(hv)
        per_tok = F.binary_cross_entropy(b, targets, reduction="none")
        head_tok = F.binary_cross_entropy(hv, head_targets, reduction="none").mean(dim=-1)
        w = mask.to(per_tok.dtype)
        denom = w.sum(dim=1).clamp_min(1.0)
        main = ((per_tok * w).sum(dim=1) / denom).mean()
        aux = ((head_tok * w).sum(dim=1) / denom).mean()
        return main + auxiliary_weight * aux


def actor_surrogate_loss(ratio, advantages, mask, clip_eps: float, loss_norm: float = 0.0):
    """PPO surrogate loss: unnormalized token-sum (loss_norm=0, Tanmay parity) or Dr. GRPO fixed-constant norm."""
    import torch

    loss = -torch.minimum(ratio * advantages, ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * advantages)
    raw = (loss * mask).sum() / mask.shape[0]
    if loss_norm > 0.0:
        return raw / loss_norm
    return raw


def compute_segment_ev(rollouts: list[dict[str, Any]]) -> tuple[float, float, float]:
    if len(rollouts) < 2:
        return 0.0, 0.0, 0.0
    rets = [float(ro["reward"]) for ro in rollouts]
    mean_r = sum(rets) / len(rets)
    var_r = sum((r - mean_r) ** 2 for r in rets) / len(rets)
    if var_r < 1e-8:
        return 0.0, 0.0, 0.0
    segs: list[list[float]] = [[], [], []]
    for ro in rollouts:
        b = ro["baseline"][0].detach().float()
        t_len = int(b.shape[0])
        c1 = max(1, t_len // 3)
        c2 = max(c1, (2 * t_len) // 3)
        segs[0].append(float(b[:c1].mean().item()))
        segs[1].append(float(b[c1:c2].mean().item()) if c2 > c1 else float(b[c1 - 1].item()))
        segs[2].append(float(b[c2:].mean().item()) if t_len > c2 else float(b[-1].item()))
    evs: list[float] = []
    for preds in segs:
        res = [r - p for r, p in zip(rets, preds)]
        m_res = sum(res) / len(res)
        v_res = sum((x - m_res) ** 2 for x in res) / len(res)
        evs.append(1.0 - v_res / var_r)
    return evs[0], evs[1], evs[2]


def pass_at_k_unbiased(n: int, c: int, k: int) -> float:
    """Unbiased combinatorial pass@k estimator (Chen et al., 2021)."""
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def compute_pass_at_k_dict(per_problem: list[dict[str, Any]], n_samples: int) -> dict[str, float]:
    ks = [k for k in (1, 2, 4, 8, 16) if k <= n_samples]
    out: dict[str, float] = {}
    for k in ks:
        vals = [
            pass_at_k_unbiased(
                len(pp["samples_meta"]),
                sum(1 for s in pp["samples_meta"] if s["exact"] >= 1.0 - 1e-6),
                k,
            )
            for pp in per_problem
        ]
        out[f"pass@{k}"] = round(100.0 * sum(vals) / max(1, len(vals)), 2)
    return out


def _extract_last_boxed_dapo(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def grade_gpqa_single(completion: str, gold_answer: str) -> tuple[float, str | None]:
    """Deterministic GPQA Diamond A-D grader (zero random guessing)."""
    gold = str(gold_answer).strip().upper()
    if not gold:
        return 0.0, None
    if "</think>" in completion:
        tail = completion.split("</think>")[-1]
    elif "<think>" in completion:
        return 0.0, None
    else:
        tail = completion

    def _clean(raw: str | None) -> str | None:
        if not raw:
            return None
        s = raw.strip()
        for _ in range(3):
            s = re.sub(r"^\\(?:text|mathrm|mathbf|textbf|boldsymbol|rm|bf)\s*\{(.*)\}$", r"\1", s.strip())
            s = s.strip().strip("$").strip()
        m = re.fullmatch(r"\(?([A-D])\)?\.?", s, flags=re.IGNORECASE)
        if m:
            return m.group(1).upper()
        m2 = re.match(r"^(?:option\s+)?\(?([A-D])(?:\)|\.|\s|$)", s, flags=re.IGNORECASE)
        return m2.group(1).upper() if m2 else None

    pred = _clean(_extract_last_boxed_dapo(tail))
    if pred is None:
        matches = re.findall(
            r"(?i)(?:final\s+answer|the\s+correct\s+answer\s+is|the\s+answer\s+is|answer)\s*(?::|is)?\s*\*?\*?\s*\$?(?:\\(?:text|mathrm|mathbf)\{)?\(?([A-D])\)?(?:\})?\$?\*?\*?(?:\b|\)|\.|$)",
            tail,
        )
        if matches:
            pred = matches[-1].upper()
    return (1.0 if pred == gold else 0.0), None


def split_entropy_by_think(ent_1d, token_ids: list[int], think_end_id: int | None) -> tuple[float, float, float]:
    """Mean output, reasoning, and answer token entropies matching official POISE."""
    vals = [float(x) for x in ent_1d.detach().float().cpu().tolist()]
    if not vals:
        return 0.0, 0.0, 0.0
    out_mean = sum(vals) / len(vals)
    if think_end_id is None or think_end_id not in token_ids:
        return out_mean, out_mean, 0.0
    split_idx = len(token_ids) - 1 - token_ids[::-1].index(think_end_id)
    reas = vals[: split_idx + 1]
    ans = vals[split_idx + 1 :]
    return out_mean, (sum(reas) / len(reas) if reas else 0.0), (sum(ans) / len(ans) if ans else 0.0)


def pool_last_n(hidden_2d, n: int = 10):
    import numpy as np

    if hidden_2d.shape[0] == 0:
        return np.zeros((hidden_2d.shape[-1],), dtype=np.float32)
    k = max(1, min(int(n), int(hidden_2d.shape[0])))
    return hidden_2d[-k:].float().mean(dim=0).cpu().numpy().astype(np.float32)


class OnlineOfficialPOISE:
    """Official holi-lab/POISE L19 + entropy ridge estimator wrapper (exact match to train_guru.py)."""

    def __init__(self, bootstrap_steps: int = 16, refit_every: int = 1, min_fit_rows: int = 16, seed: int = 42):
        from poise.estimator import EstimatorFitConfig, FeatureBuilderConfig

        poise_cfg_dir = Path("/opt/poise/src/poise/config")
        self.feature_config = FeatureBuilderConfig.from_dict(
            json.loads((poise_cfg_dir / "feature_builder_config_qwen3_4b.json").read_text())
        )
        self.fit_config = EstimatorFitConfig.from_dict(
            json.loads((poise_cfg_dir / "estimator_fit_config_qwen3_4b.json").read_text())
        )
        self.bootstrap_steps = bootstrap_steps
        self.refit_every = refit_every
        self.min_fit_rows = min_fit_rows
        self.seed = seed
        self.buffer_limit = 4096
        self.buffer: list[list[dict[str, Any]]] = []
        self.row_count = 0
        self.estimator: Any = None
        self.observed_steps = 0
        self.retrain_count = 0

    def compute_baselines_and_update(
        self,
        step: int,
        rewards: list[float],
        prompt_vecs: list[Any],
        response_vecs: list[Any],
        scalar_dicts: list[dict[str, float]],
    ) -> tuple[list[float], dict[str, float]]:
        import torch
        from poise.core import compute_group_targets_and_cross_baselines
        from poise.estimator import fit_estimator

        n = len(rewards)
        assert n % 2 == 0, f"Official POISE requires group_size=2, got {n}"
        feat_rows = []
        uid_to_indices: dict[str, list[int]] = {}
        for i in range(n):
            uid = f"step{step}_g{i // 2}"
            uid_to_indices.setdefault(uid, []).append(i)
            feat_rows.append({
                "uid": uid,
                "domain": "math",
                "prompt_hidden": prompt_vecs[i],
                "response_hidden": response_vecs[i],
                "response_features": scalar_dicts[i],
            })

        preds = [0.0] * n
        used_est = [False] * n
        if step > self.bootstrap_steps and self.estimator is not None:
            for i in range(n):
                preds[i] = float(
                    self.estimator.predict_value(
                        prompt_hidden=feat_rows[i]["prompt_hidden"],
                        response_hidden=feat_rows[i]["response_hidden"],
                        response_features=feat_rows[i]["response_features"],
                    )
                )
                used_est[i] = True

        targets_t, cross_b_t = compute_group_targets_and_cross_baselines(
            reward_sums=torch.tensor(rewards, dtype=torch.float32),
            value_predictions=torch.tensor(preds, dtype=torch.float32),
            uid_to_indices=uid_to_indices,
            group_size=2,
            target_mode=self.fit_config.target_mode,
        )

        baselines = [0.0] * n
        used_cnt = 0
        for uid, idxs in uid_to_indices.items():
            i0, i1 = idxs
            if used_est[i0] and used_est[i1]:
                baselines[i0] = float(cross_b_t[i0].item())
                baselines[i1] = float(cross_b_t[i1].item())
                used_cnt += 2
            else:
                baselines[i0] = float(rewards[i1])
                baselines[i1] = float(rewards[i0])

        self.observed_steps += 1
        for uid, idxs in uid_to_indices.items():
            grp = []
            for idx in idxs:
                rc = dict(feat_rows[idx])
                rc["target"] = float(targets_t[idx].item())
                rc["reward"] = float(rewards[idx])
                grp.append(rc)
            self.buffer.append(grp)
            self.row_count += len(grp)
        while self.buffer and self.row_count > self.buffer_limit:
            self.row_count -= len(self.buffer.pop(0))

        should_fit = self.row_count >= self.min_fit_rows and (
            (self.estimator is None and step >= self.bootstrap_steps)
            or (self.estimator is not None and self.observed_steps % self.refit_every == 0)
        )
        if should_fit:
            flat_rows = [r for grp in self.buffer for r in grp]
            if len({r["target"] for r in flat_rows}) >= 2:
                est, _ = fit_estimator(rows=flat_rows, feature_config=self.feature_config, fit_config=self.fit_config)
                self.estimator = est
                self.retrain_count += 1

        zero_adv = sum(1 for r, b in zip(rewards, baselines) if abs(r - b) < 1e-8)
        return baselines, {
            "poise/used_estimator_frac": used_cnt / max(1, n),
            "poise/zero_adv_frac": zero_adv / max(1, n),
            "poise/ready_math": float(self.estimator is not None),
            "poise/buf_math": float(self.row_count),
            "poise/retrains_total": float(self.retrain_count),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "buffer": self.buffer,
            "row_count": self.row_count,
            "estimator": self.estimator,
            "observed_steps": self.observed_steps,
            "retrain_count": self.retrain_count,
        }

    def load_state_dict(self, st: dict[str, Any]) -> None:
        self.buffer = st["buffer"]
        self.row_count = int(st["row_count"])
        self.estimator = st["estimator"]
        self.observed_steps = int(st["observed_steps"])
        self.retrain_count = int(st["retrain_count"])


def sequence_log_probs(logits, tokens, temperature: float = 1.0, need_entropy: bool = False):
    import torch
    from torch.utils.checkpoint import checkpoint

    def _chunk_lp(chunk_logits, chunk_tokens):
        lp = torch.log_softmax(chunk_logits.float() / temperature, dim=-1)
        return lp.gather(-1, chunk_tokens.unsqueeze(-1)).squeeze(-1)

    lps = []
    ents = [] if need_entropy else None
    for start in range(0, logits.shape[1], 256):
        x = logits[:, start : start + 256]
        y = tokens[:, start : start + 256]
        if torch.is_grad_enabled() and x.requires_grad:
            assert not need_entropy
            lps.append(checkpoint(_chunk_lp, x, y, use_reentrant=False))
        else:
            log_p = torch.log_softmax(x.float() / temperature, dim=-1)
            lps.append(log_p.gather(-1, y.unsqueeze(-1)).squeeze(-1))
            if need_entropy:
                p = log_p.exp()
                ents.append(-(p * log_p).sum(dim=-1))
    lp_all = torch.cat(lps, dim=1)
    if need_entropy:
        return lp_all, torch.cat(ents, dim=1)
    return lp_all


def position_ids_from_mask(attention_mask):
    return (attention_mask.long().cumsum(dim=-1) - 1).masked_fill(attention_mask == 0, 0)


def disable_dropout(model) -> None:
    for m in model.modules():
        if m.__class__.__name__.startswith("Dropout"):
            m.p = 0.0


# ---------------------------------------------------------------------------
# 1. Dataset Prep & Model Caching (CPU, cached permanently on /vol)
# ---------------------------------------------------------------------------

@app.function(
    image=prep_image,
    cpu=4,
    memory=8192,
    timeout=1800,
    volumes={"/vol": vol},
    secrets=[hf_secret],
)
def prepare_dapo_assets(
    include_thinking_model: bool = False,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Download pinned DAPO-Math-17k, dedup vs MATH-500/AIME'24/'25, create train/val/eval splits, cache models."""
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    from math_verify import parse, verify

    vol.reload()
    os.environ["HF_HOME"] = "/vol/hf_cache"
    DAPO_DATA_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = DAPO_DATA_DIR / "manifest.json"

    # 1. Cache model snapshots on /vol
    base_dir = Path(f"/vol/models/qwen3_4b_base_{QWEN3_4B_BASE_REV[:12]}")
    if not (base_dir / "config.json").is_file():
        print(f"[prep] Downloading {QWEN3_4B_BASE_MODEL}@{QWEN3_4B_BASE_REV[:12]}...", flush=True)
        snapshot_download(QWEN3_4B_BASE_MODEL, revision=QWEN3_4B_BASE_REV, local_dir=str(base_dir))
    if include_thinking_model:
        think_dir = Path(f"/vol/models/qwen3_4b_{QWEN3_4B_REV[:12]}")
        if not (think_dir / "config.json").is_file():
            snapshot_download(QWEN3_4B_MODEL, revision=QWEN3_4B_REV, local_dir=str(think_dir))
        eagle_dir = Path("/vol/models/qwen3_4b_eagle3")
        if not (eagle_dir / "config.json").is_file():
            snapshot_download(QWEN3_EAGLE3_MODEL, local_dir=str(eagle_dir))

    needed = ("train.jsonl", "dapo_val.jsonl", "dapo_test.jsonl", "math500.jsonl", "aime24.jsonl", "aime25.jsonl", "aime26.jsonl")
    if manifest_path.is_file() and not force_rebuild and all((DAPO_DATA_DIR / f).is_file() for f in needed):
        vol.commit()
        meta = json.loads(manifest_path.read_text())
        print("[prep] Using cached DAPO-Math-17k manifest:", json.dumps(meta["counts"]), flush=True)
        return meta

    def _valid_gold(g: Any) -> bool:
        return bool(isinstance(g, str) and g.strip() and parse(g, extraction_mode="first_match", fallback_mode="no_fallback"))

    def _get_field(r: dict[str, Any], keys: tuple[str, ...]) -> str:
        for k in keys:
            val = r.get(k)
            if val is not None and str(val).strip():
                return str(val).strip()
        raise ValueError(f"Missing fields {keys} in {list(r.keys())}")

    # Load benchmark suites first for exact & normalized decontamination
    bench_specs = [
        ("math500", "HuggingFaceH4/MATH-500", "test", ("problem", "question"), ("answer", "solution")),
        ("aime24", "HuggingFaceH4/aime_2024", "train", ("problem", "question"), ("answer",)),
        ("aime25", "math-ai/aime25", "test", ("problem", "question"), ("answer",)),
        ("aime26", "MathArena/aime_2026", None, ("problem", "question"), ("answer", "final_answer")),
    ]
    bench_rows: dict[str, list[dict[str, Any]]] = {}
    bench_norm_sets: dict[str, set[str]] = {}
    for bname, hf_id, split, q_keys, a_keys in bench_specs:
        if split is None:
            ds_dict = load_dataset(hf_id)
            ds = ds_dict["train"] if "train" in ds_dict else next(iter(ds_dict.values()))
        else:
            ds = load_dataset(hf_id, split=split)
        items = []
        norm_set = set()
        for i, row in enumerate(ds):
            prob = _get_field(row, q_keys)
            ans = str(_get_field(row, a_keys)).strip()
            norm_set.add(norm_problem(prob))
            items.append({"index": i, "id": f"{bname}_{row.get('id', i)}", "problem": prob, "gold": ans})
        bench_rows[bname] = items
        bench_norm_sets[bname] = norm_set

    # Stream & deduplicate DAPO-Math-17k at Tanmay's exact pinned revision
    dedup_targets = ("math500", "aime24", "aime25")
    source = load_dataset(DAPO_DATASET, split="train", streaming=True, revision=DAPO_DATASET_REV)
    seen: set[str] = set()
    gold_by_key: dict[str, str] = {}
    conflicts: set[str] = set()
    candidates: list[dict[str, Any]] = []
    nrows = duplicates = invalid = 0
    overlaps = {b: 0 for b in dedup_targets}

    for row in source:
        nrows += 1
        prompt = row.get("prompt")
        if not isinstance(prompt, list) or len(prompt) != 1 or prompt[0].get("role") != "user":
            raise ValueError(f"Unexpected DAPO prompt schema at row {nrows}")
        original = str(prompt[0]["content"])
        problem = strip_dapo_wrapper(original)
        key = norm_problem(problem)
        if not key:
            invalid += 1
            continue
        gold = (row.get("reward_model") or {}).get("ground_truth")
        if key in seen:
            duplicates += 1
            prev = gold_by_key.get(key)
            if prev is not None and gold != prev:
                try:
                    if not _valid_gold(gold) or not verify(parse(prev), parse(gold)):
                        conflicts.add(key)
                except Exception:
                    conflicts.add(key)
            continue
        seen.add(key)
        gold_by_key[key] = str(gold) if gold is not None else ""
        is_overlap = False
        for b in dedup_targets:
            if key in bench_norm_sets[b]:
                overlaps[b] += 1
                is_overlap = True
        if is_overlap:
            continue
        if not _valid_gold(gold):
            invalid += 1
            continue
        candidates.append({
            "id": hashlib.sha256(key.encode()).hexdigest()[:16],
            "problem": problem,
            "gold": str(gold).strip(),
            "source_index": str((row.get("extra_info") or {}).get("index", "")),
        })

    candidates = [r for r in candidates if norm_problem(r["problem"]) not in conflicts]
    assert len(candidates) >= 1000, f"Too few DAPO candidates: {len(candidates)}"

    # Deterministic shuffle & split: 200 validation, 200 test, remainder train (seed=42)
    rng = random.Random(42)
    rng.shuffle(candidates)
    val_rows = candidates[:200]
    test_rows = candidates[200:400]
    train_rows = candidates[400:]

    def _write_jsonl(fname: str, rows_list: list[dict[str, Any]]) -> str:
        p = DAPO_DATA_DIR / fname
        with p.open("w", encoding="utf-8") as f:
            for idx, r in enumerate(rows_list):
                rec = dict(r, index=idx)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return hashlib.sha256("\n".join(str(r["id"]) for r in rows_list).encode()).hexdigest()[:16]

    hashes = {
        "train": _write_jsonl("train.jsonl", train_rows),
        "dapo_val": _write_jsonl("dapo_val.jsonl", val_rows),
        "dapo_test": _write_jsonl("dapo_test.jsonl", test_rows),
    }
    for bname, items in bench_rows.items():
        hashes[bname] = _write_jsonl(f"{bname}.jsonl", items)

    manifest = {
        "dataset": DAPO_DATASET,
        "dataset_revision": DAPO_DATASET_REV,
        "base_model": QWEN3_4B_BASE_MODEL,
        "base_revision": QWEN3_4B_BASE_REV,
        "source_rows": nrows,
        "unique_problems": len(seen),
        "duplicates": duplicates,
        "conflicts_dropped": len(conflicts),
        "invalid_dropped": invalid,
        "overlaps_dropped": overlaps,
        "split_seed": 42,
        "counts": {
            "train": len(train_rows),
            "dapo_val": len(val_rows),
            "dapo_test": len(test_rows),
            **{b: len(items) for b, items in bench_rows.items()},
        },
        "hashes": hashes,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    vol.commit()
    print("[prep] Prepared DAPO-Math-17k cleanly:", json.dumps(manifest["counts"]), flush=True)
    return manifest


# ---------------------------------------------------------------------------
# 2. Isolated Network-Blocked gVisor Math Verifier
# ---------------------------------------------------------------------------

@app.function(image=verifier_image, cpu=2, memory=4096, timeout=300, block_network=True)
def score_dapo_math_chunk(items: list[dict[str, Any]], strip_think: bool = False) -> list[dict[str, Any]]:
    from importlib.metadata import version

    expected = {"math-verify": "0.9.0", "latex2sympy2-extended": "1.11.0", "antlr4-python3-runtime": "4.13.2"}
    actual = {k: version(k) for k in expected}
    if actual != expected:
        raise RuntimeError(f"Verifier version mismatch: {actual} != {expected}")

    out = []
    for it in items:
        kind = it.get("kind", "math")
        if kind == "gpqa":
            sc, err = grade_gpqa_single(it["completion"], it["gold"])
        else:
            golds = it.get("gold_answers") or [it["gold"]]
            sc, err = 0.0, None
            for g in golds:
                sc_i, err_i = grade_trl_math_single(it["completion"], g, strip_think=strip_think)
                if err_i is not None and err is None:
                    err = err_i
                if sc_i >= 1.0 - 1e-6:
                    sc, err = 1.0, None
                    break
        out.append({"index": it["index"], "sample_idx": it.get("sample_idx", 0), "score": sc, "error": err})
    return out


# ---------------------------------------------------------------------------
# 3. B200 Single-GPU RLVR Trainer for DAPO-Math-17K
# ---------------------------------------------------------------------------

@app.function(
    image=gpu_image,
    gpu="B200",
    cpu=4,
    memory=65536,
    timeout=60 * 60 * 6,
    volumes={"/vol": vol},
    secrets=[wandb_secret],
)
def train_dapo_arm(
    run_name: str,
    critic: str = "mean_mcpo",
    thinking: bool = True,
    token_budget: int = 10_000_000,
    batch_size: int = 32,
    mini_batch_size: int = 8,
    group_size: int = 4,
    ppo_epochs: int = 2,
    critic_epochs: int = 1,
    learning_rate: float = 1e-5,
    critic_learning_rate: float = 1e-4,
    clip_epsilon: float = 0.2,
    critic_aux_weight: float = 0.25,
    loss_norm: float = 0.0,
    max_prompt_length: int = 4096,
    max_completion_length: int = 16384,
    seed: int = 42,
    save_every_tokens: int = 1_000_000,
    max_steps: int = 0,
    ratio_tolerance: float = 0.01,
    max_sync_median_dev: float = 0.05,
    wandb_group: str = "dapo-4b-thinking",
) -> dict[str, Any]:
    """Train one DAPO-Math-17k arm on B200 with warm in-process vLLM 0.17.1 + milestone saves (1M/5M/10M)."""
    import torch
    import wandb
    from peft import LoraConfig, PeftModel, get_peft_model
    from torch.nn.utils import clip_grad_norm_
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    from mlcppo import MultiLayerCritic

    valid_critics = {"mean_mcpo", "prompt_v0", "final_head", "l19_mlp", "l19_v0", "poise_l19", "batch_loo", "dr_grpo"}
    assert critic in valid_critics, f"Unknown critic={critic}; expected one of {valid_critics}"
    if mini_batch_size <= 0:
        mini_batch_size = batch_size
    assert batch_size % mini_batch_size == 0, f"batch_size={batch_size} not divisible by mini_batch_size={mini_batch_size}"
    if critic == "dr_grpo":
        assert batch_size % group_size == 0, f"batch_size={batch_size} must be divisible by group_size={group_size}"
    if critic == "poise_l19":
        assert batch_size % 2 == 0, "poise_l19 requires even batch_size (group_size=2)"

    vol.reload()
    os.environ["HF_HOME"] = "/tmp/hf_cache"
    os.environ["HF_HUB_OFFLINE"] = "1"

    if thinking:
        model_dir = f"/vol/models/qwen3_4b_{QWEN3_4B_REV[:12]}"
        model_id = QWEN3_4B_MODEL
    else:
        model_dir = f"/vol/models/qwen3_4b_base_{QWEN3_4B_BASE_REV[:12]}"
        model_id = QWEN3_4B_BASE_MODEL
    assert (Path(model_dir) / "config.json").is_file(), f"Missing model snapshot {model_dir}; run --mode stage0 first."

    train_path = DAPO_DATA_DIR / "train.jsonl"
    assert train_path.is_file(), f"Missing {train_path}; run --mode stage0 first."

    out_dir = Path(f"/vol/runs/{run_name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    latest_dir = out_dir / "latest"

    # Skip if already completed full token_budget
    if (out_dir / "final" / "adapter_config.json").is_file() and (latest_dir / "train_state.pt").is_file():
        st_done = torch.load(latest_dir / "train_state.pt", map_location="cpu", weights_only=False)
        if int(st_done.get("token_count", 0)) >= token_budget:
            print(f"[dapo-train {run_name}] Already completed ({st_done['token_count']:,} >= {token_budget:,}); skipping!", flush=True)
            return {
                "run_name": run_name,
                "critic": critic,
                "thinking": thinking,
                "steps": int(st_done.get("step", 0)),
                "generated_tokens": int(st_done["token_count"]),
                "final_adapter_rel_path": f"runs/{run_name}/final",
                "skipped_already_done": True,
            }

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda", 0)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    rows = [json.loads(line) for line in train_path.open("r", encoding="utf-8") if line.strip()]
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    stop_token_ids = [QWEN3_EOS_ID] if thinking else [tokenizer.eos_token_id]
    think_end_ids = tokenizer.encode("</think>", add_special_tokens=False)
    think_end_id = think_end_ids[-1] if think_end_ids else None

    # 1. Load PyTorch policy (LoRA r=32, alpha=64, exact Tanmay target_modules)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    resuming = (latest_dir / "train_state.pt").is_file() and (latest_dir / "adapter_config.json").is_file()
    if resuming:
        print(f"[dapo-train {run_name}] Resuming from {latest_dir}", flush=True)
        model = PeftModel.from_pretrained(base_model, str(latest_dir), is_trainable=True)
    else:
        model = get_peft_model(
            base_model,
            LoraConfig(
                r=32,
                lora_alpha=64,
                lora_dropout=0.0,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                task_type="CAUSAL_LM",
            ),
        )
    model.to(device)
    disable_dropout(model)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    trainable = [p for p in model.parameters() if p.requires_grad]

    cfg = getattr(model.config, "text_config", model.config)
    hidden_size = int(cfg.hidden_size)
    num_layers = int(cfg.num_hidden_layers)
    assert num_layers == 36, f"Expected 36 layers for Qwen3-4B*, got {num_layers}"

    # 2. Build selected critic module
    critic_net = None
    critic_layers: list[int] = []
    poise_bank = None
    if critic in {"mean_mcpo", "prompt_v0"}:
        critic_layers = list(range(1, num_layers + 1))
        critic_net = MultiLayerCritic(hidden_size, critic_layers, head_size=256, aggregation="mean").to(device=device, dtype=torch.float32)
    elif critic == "final_head":
        critic_layers = [num_layers]
        critic_net = MultiLayerCritic(hidden_size, critic_layers, head_size=256, aggregation="mean").to(device=device, dtype=torch.float32)
    elif critic in {"l19_mlp", "l19_v0"}:
        critic_layers = [20]  # hidden_states[20] == output of 0-indexed model.layers[19]
        critic_net = MultiLayerCritic(hidden_size, critic_layers, head_size=256, aggregation="mean").to(device=device, dtype=torch.float32)
    elif critic == "poise_l19":
        critic_layers = [20]
        poise_bank = OnlineOfficialPOISE(bootstrap_steps=16, refit_every=1, min_fit_rows=16, seed=seed)

    policy_optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=0.0)
    critic_optimizer = torch.optim.AdamW(critic_net.parameters(), lr=critic_learning_rate) if critic_net is not None else None

    step = 0
    token_count = 0
    next_save_tokens = save_every_tokens
    saved_1m = False
    saved_5m = False
    order = list(range(len(rows)))
    data_rng = random.Random(seed)
    data_rng.shuffle(order)
    cursor = 0

    if resuming:
        st = torch.load(latest_dir / "train_state.pt", map_location="cpu", weights_only=False)
        step = int(st["step"])
        token_count = int(st["token_count"])
        next_save_tokens = int(st.get("next_save_tokens", token_count + save_every_tokens))
        saved_1m = bool(st.get("saved_1m", False))
        saved_5m = bool(st.get("saved_5m", False))
        cursor = int(st["cursor"])
        order = list(st["order"])
        data_rng.setstate(st["data_rng_state"])
        policy_optimizer.load_state_dict(st["policy_opt"])
        if critic_net is not None and st.get("critic_state") is not None:
            critic_net.load_state_dict(st["critic_state"])
            critic_optimizer.load_state_dict(st["critic_opt"])
        if poise_bank is not None and st.get("poise_state") is not None:
            poise_bank.load_state_dict(st["poise_state"])
        print(f"[dapo-train {run_name}] Resumed at step={step}, tokens={token_count:,}", flush=True)

    # 3. Boot warm in-process vLLM 0.17.1 on the same B200 (180 GB fits vLLM + PyTorch side-by-side without sleep!)
    vllm_kwargs: dict[str, Any] = {
        "model": model_dir,
        "dtype": "bfloat16",
        "max_model_len": max_prompt_length + max_completion_length,
        "gpu_memory_utilization": 0.45,
        "enable_lora": True,
        "max_lora_rank": 32,
        "max_loras": 1,
        "max_num_seqs": batch_size,
        "enable_prefix_caching": True,
        "disable_log_stats": True,
    }
    if thinking:
        eagle_dir = Path("/vol/models/qwen3_4b_eagle3")
        if (eagle_dir / "config.json").is_file():
            vllm_kwargs["speculative_config"] = {
                "method": "eagle3",
                "model": str(eagle_dir),
                "num_speculative_tokens": 3,
            }
    llm = LLM(**vllm_kwargs)

    sync_root = Path(f"/tmp/dapo_sync_lora_{run_name}")
    sync_root.mkdir(parents=True, exist_ok=True)

    def _save_ckpt(tag: str) -> None:
        dst = out_dir / tag
        dst.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(dst))
        state = {
            "step": step,
            "token_count": token_count,
            "next_save_tokens": next_save_tokens,
            "saved_1m": saved_1m,
            "saved_5m": saved_5m,
            "cursor": cursor,
            "order": order,
            "data_rng_state": data_rng.getstate(),
            "policy_opt": policy_optimizer.state_dict(),
            "critic_state": critic_net.state_dict() if critic_net is not None else None,
            "critic_opt": critic_optimizer.state_dict() if critic_optimizer is not None else None,
            "poise_state": poise_bank.state_dict() if poise_bank is not None else None,
        }
        torch.save(state, dst / "train_state.pt")
        vol.commit()
        print(f"[dapo-train {run_name}] Saved checkpoint '{tag}' at step={step}, tokens={token_count:,}", flush=True)

    def _next_prompts(n_needed: int) -> list[dict[str, Any]]:
        nonlocal cursor
        chosen = []
        while len(chosen) < n_needed:
            if cursor >= len(order):
                data_rng.shuffle(order)
                cursor = 0
            chosen.append(rows[order[cursor]])
            cursor += 1
        return chosen

    run = wandb.init(
        project=WANDB_PROJECT,
        name=run_name,
        group=wandb_group,
        job_type="dapo-train",
        tags=[critic, "dapo-math-17k", "thinking" if thinking else "base", f"bs{batch_size}-mb{mini_batch_size}", f"seed-{seed}"],
        config={
            "run_name": run_name,
            "model_id": model_id,
            "thinking": thinking,
            "critic": critic,
            "token_budget": token_budget,
            "batch_size": batch_size,
            "mini_batch_size": mini_batch_size,
            "group_size": group_size if critic == "dr_grpo" else 1,
            "ppo_epochs": ppo_epochs,
            "critic_epochs": critic_epochs,
            "learning_rate": learning_rate,
            "critic_learning_rate": critic_learning_rate,
            "clip_epsilon": clip_epsilon,
            "loss_norm": loss_norm,
            "max_completion_length": max_completion_length,
            "seed": seed,
        },
        resume="allow",
    )

    metrics_file = out_dir / "metrics.jsonl"
    t_train_start = time.monotonic()

    try:
        while token_count < token_budget:
            if max_steps > 0 and step >= max_steps:
                break
            step += 1
            t_step = time.monotonic()

            # A. Sync LoRA weights to a fresh per-step dir (guarantees zero stale vLLM adapter cache)
            t_sync = time.monotonic()
            step_lora_dir = sync_root / f"step_{step}"
            if step_lora_dir.exists():
                shutil.rmtree(step_lora_dir)
            model.save_pretrained(str(step_lora_dir))
            prev_lora_dir = sync_root / f"step_{step - 2}"
            if prev_lora_dir.exists():
                shutil.rmtree(prev_lora_dir, ignore_errors=True)
            lora_req = LoRARequest(f"step_{step}", step, str(step_lora_dir))
            sync_s = time.monotonic() - t_sync

            # B. Generate rollouts on B200
            t_gen = time.monotonic()
            if critic == "dr_grpo":
                n_prompts = batch_size // group_size
                batch_prompts = _next_prompts(n_prompts)
                n_per_prompt = group_size
            elif critic == "poise_l19":
                n_prompts = batch_size // 2
                batch_prompts = _next_prompts(n_prompts)
                n_per_prompt = 2
            else:
                batch_prompts = _next_prompts(batch_size)
                n_per_prompt = 1

            prompt_ids_list: list[list[int]] = []
            for r in batch_prompts:
                if thinking:
                    p_txt = tokenizer.apply_chat_template(
                        format_thinking_math_messages(r["problem"]),
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=True,
                    )
                else:
                    p_txt = format_base_math_prompt(r["problem"])
                p_ids = tokenizer.encode(p_txt, add_special_tokens=False)
                if len(p_ids) > max_prompt_length:
                    p_ids = p_ids[:max_prompt_length]
                prompt_ids_list.append(p_ids)

            sp = SamplingParams(
                n=n_per_prompt,
                temperature=1.0,
                top_p=1.0,
                top_k=-1,
                max_tokens=max_completion_length,
                seed=seed * 10000 + step,
                detokenize=False,
                ignore_eos=True,
                stop_token_ids=stop_token_ids,
                include_stop_str_in_output=True,
                logprobs=1,
            )
            vllm_outs = llm.generate(
                [{"prompt_token_ids": p} for p in prompt_ids_list],
                sampling_params=sp,
                lora_request=lora_req,
                use_tqdm=False,
            )
            torch.cuda.empty_cache()
            gen_s = time.monotonic() - t_gen

            # Unpack rollouts & verify rewards in isolated gVisor CPU workers
            t_ver = time.monotonic()
            flat_items: list[dict[str, Any]] = []
            verify_payloads: list[dict[str, Any]] = []
            for p_idx, (row, p_ids, req_out) in enumerate(zip(batch_prompts, prompt_ids_list, vllm_outs)):
                for s_idx, o in enumerate(req_out.outputs):
                    comp_ids = list(o.token_ids)
                    if not comp_ids:
                        comp_ids = [stop_token_ids[0]]
                    vllm_lps = []
                    if o.logprobs:
                        for tid, lp_dict in zip(comp_ids, o.logprobs):
                            vllm_lps.append(float(lp_dict[tid].logprob) if (lp_dict and tid in lp_dict) else 0.0)
                    else:
                        vllm_lps = [0.0] * len(comp_ids)
                    comp_txt = tokenizer.decode(comp_ids, skip_special_tokens=True)
                    idx_flat = len(flat_items)
                    flat_items.append({
                        "prompt_ids": p_ids,
                        "comp_ids": comp_ids,
                        "vllm_lps": vllm_lps,
                        "completion": comp_txt,
                        "finish_reason": o.finish_reason,
                        "is_loop": detect_repetition_loop(comp_ids, finish_reason=o.finish_reason),
                        "gold": row["gold"],
                    })
                    verify_payloads.append({"index": idx_flat, "sample_idx": 0, "completion": comp_txt, "gold": row["gold"]})

            n_chunks = min(len(verify_payloads), 4)
            v_chunks = [verify_payloads[i::n_chunks] for i in range(n_chunks)]
            v_outs = list(score_dapo_math_chunk.map(v_chunks, kwargs={"strip_think": thinking}))
            reward_map: dict[int, tuple[float, str | None]] = {}
            for chunk in v_outs:
                for res in chunk:
                    reward_map[res["index"]] = (float(res["score"]), res["error"])
            verify_errors = sum(1 for _, (_, err) in reward_map.items() if err is not None)
            rewards_list = [reward_map[i][0] for i in range(len(flat_items))]
            ver_s = time.monotonic() - t_ver

            # C. Old-policy forward pass (exact PyTorch old_log_probs + critic hidden features + sync check)
            t_fwd = time.monotonic()
            model.eval()
            rollouts: list[dict[str, Any]] = []
            sync_devs: list[float] = []
            tis_gt2_count = 0
            tis_total_count = 0
            need_hs = (critic_net is not None) or (poise_bank is not None)
            is_prompt_only = critic in {"prompt_v0", "l19_v0"}
            poise_p_vecs: list[Any] = []
            poise_r_vecs: list[Any] = []
            poise_scalars: list[dict[str, float]] = []

            with torch.no_grad():
                for idx_f, item in enumerate(flat_items):
                    p_ids = item["prompt_ids"]
                    c_ids = item["comp_ids"]
                    full_ids = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
                    attn_mask = torch.ones_like(full_ids)
                    pos_ids = position_ids_from_mask(attn_mask)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, cache_enabled=False):
                        out = model(input_ids=full_ids, attention_mask=attn_mask, position_ids=pos_ids, output_hidden_states=need_hs, use_cache=False)
                    start = len(p_ids) - 1
                    logits = out.logits[:, start : start + len(c_ids)]
                    comp_t = torch.tensor([c_ids], dtype=torch.long, device=device)
                    if poise_bank is not None:
                        old_lp, ent_t = sequence_log_probs(logits, comp_t, temperature=1.0, need_entropy=True)
                        h19 = out.hidden_states[20][0]
                        poise_p_vecs.append(pool_last_n(h19[: len(p_ids)], n=10))
                        poise_r_vecs.append(pool_last_n(h19[len(p_ids) : len(p_ids) + len(c_ids)], n=10))
                        out_e, reas_e, ans_e = split_entropy_by_think(ent_t[0], c_ids, think_end_id)
                        poise_scalars.append({
                            "output_mean_token_entropy": out_e,
                            "reasoning_mean_token_entropy": reas_e,
                            "answer_mean_token_entropy": ans_e,
                        })
                    else:
                        old_lp = sequence_log_probs(logits, comp_t, temperature=1.0)
                    v_lp = torch.tensor([item["vllm_lps"]], dtype=torch.float32, device=device)
                    diff = (old_lp - v_lp).abs()
                    sync_devs.append(float(diff.median().item()))
                    tis_r = torch.exp((old_lp - v_lp).clamp(-10.0, 10.0))
                    tis_gt2_count += int((tis_r > 2.0).sum().item())
                    tis_total_count += len(c_ids)

                    c_feats: list[Any] = []
                    if critic_net is not None:
                        if is_prompt_only:
                            # Single token prefix s_0 (last prompt token index = len(p_ids) - 1)
                            c_feats = [out.hidden_states[li][:, start : start + 1, :].detach().to("cpu", dtype=torch.bfloat16) for li in critic_layers]
                        else:
                            c_feats = [out.hidden_states[li][:, start : start + len(c_ids), :].detach().to("cpu", dtype=torch.bfloat16) for li in critic_layers]
                    del out, logits

                    rollouts.append({
                        "input_ids": full_ids.cpu(),
                        "attention_mask": attn_mask.cpu(),
                        "completions": comp_t.cpu(),
                        "old_log_probs": old_lp.detach().cpu(),
                        "mask": torch.ones((1, len(c_ids)), dtype=torch.bool),
                        "prompt_width": len(p_ids),
                        "length": len(c_ids),
                        "reward": rewards_list[idx_f],
                        "finish_reason": item["finish_reason"],
                        "is_loop": item["is_loop"],
                        "critic_features": c_feats,
                    })

            sync_med = statistics.median(sync_devs) if sync_devs else 0.0
            if sync_med > max_sync_median_dev:
                raise RuntimeError(f"vLLM/PyTorch sync_median_dev={sync_med:.5f} exceeded {max_sync_median_dev}")

            # D. Compute baselines & advantages BEFORE critic update (strictly pre-update unbiased baseline!)
            zero_group_frac = 0.0
            poise_diag: dict[str, float] = {}
            if critic == "batch_loo":
                b_vals = compute_batch_loo_baselines(rewards_list)
                for ro, bv in zip(rollouts, b_vals):
                    ro["baseline"] = torch.full((1, ro["length"]), bv, dtype=torch.float32)
                    ro["advantages"] = torch.full((1, ro["length"]), ro["reward"] - bv, dtype=torch.float32)
            elif critic == "dr_grpo":
                b_vals, zero_group_frac = compute_dr_grpo_baselines(rewards_list, group_size)
                for ro, bv in zip(rollouts, b_vals):
                    ro["baseline"] = torch.full((1, ro["length"]), bv, dtype=torch.float32)
                    ro["advantages"] = torch.full((1, ro["length"]), ro["reward"] - bv, dtype=torch.float32)
            elif critic == "poise_l19":
                b_vals, poise_diag = poise_bank.compute_baselines_and_update(
                    step=step,
                    rewards=rewards_list,
                    prompt_vecs=poise_p_vecs,
                    response_vecs=poise_r_vecs,
                    scalar_dicts=poise_scalars,
                )
                for ro, bv in zip(rollouts, b_vals):
                    ro["baseline"] = torch.full((1, ro["length"]), float(bv), dtype=torch.float32)
                    ro["advantages"] = torch.full((1, ro["length"]), float(ro["reward"] - bv), dtype=torch.float32)
            else:
                critic_net.eval()
                with torch.no_grad():
                    for ro in rollouts:
                        feats_gpu = [f.to(device=device, dtype=torch.float32) for f in ro["critic_features"]]
                        b_pred, _, _ = critic_net(feats_gpu)
                        b_pred = b_pred.float().cpu()
                        if is_prompt_only:
                            b_pred = b_pred.expand(1, ro["length"]).clone()
                        ro["baseline"] = b_pred
                        ro["advantages"] = float(ro["reward"]) - b_pred
            fwd_s = time.monotonic() - t_fwd

            # Matched-denominator diagnostics (fixes sequence vs token denominator mismatch!)
            total_actions = sum(ro["length"] for ro in rollouts)
            reward_seq_mean = sum(ro["reward"] for ro in rollouts) / len(rollouts)
            baseline_seq_mean = sum(float(ro["baseline"].mean().item()) for ro in rollouts) / len(rollouts)
            reward_tok_mean = sum(ro["reward"] * ro["length"] for ro in rollouts) / max(1, total_actions)
            baseline_tok_mean = sum(float(ro["baseline"].sum().item()) for ro in rollouts) / max(1, total_actions)
            ev_early, ev_mid, ev_late = compute_segment_ev(rollouts)

            # E. Critic update
            t_upd = time.monotonic()
            critic_loss_val = 0.0
            bf16_sat_frac = 0.0
            if critic_net is not None:
                critic_net.train()
                c_loss_sum = 0.0
                c_steps = 0
                sat_num = 0
                sat_den = 0
                for _ce in range(critic_epochs):
                    for mb_start in range(0, len(rollouts), mini_batch_size):
                        mb = rollouts[mb_start : mb_start + mini_batch_size]
                        critic_optimizer.zero_grad(set_to_none=True)
                        mb_loss = 0.0
                        for ro in mb:
                            feats_gpu = [f.to(device=device, dtype=torch.float32) for f in ro["critic_features"]]
                            b_p, hv_p, _ = critic_net(feats_gpu)
                            sat_num += int(((b_p < 1e-4) | (b_p > 1.0 - 1e-4)).sum().item())
                            sat_den += int(b_p.numel())
                            ret_t = torch.tensor([ro["reward"]], dtype=torch.float32, device=device)
                            c_mask = torch.ones((1, 1), dtype=torch.bool, device=device) if is_prompt_only else ro["mask"].to(device)
                            lv = critic_loss_bce(b_p, hv_p, ret_t, c_mask, critic_aux_weight)
                            w = 1.0 / len(mb)
                            (w * lv).backward()
                            mb_loss += w * float(lv.item())
                        clip_grad_norm_(critic_net.parameters(), 1.0, error_if_nonfinite=True)
                        critic_optimizer.step()
                        c_loss_sum += mb_loss
                        c_steps += 1
                critic_loss_val = c_loss_sum / max(1, c_steps)
                bf16_sat_frac = sat_num / max(1, sat_den)
            for ro in rollouts:
                ro["critic_features"] = []

            # F. Actor PPO update
            model.train()
            actor_loss_sum = 0.0
            clipped_tokens_total = 0
            pre_clip_gnorms: list[float] = []
            skip_actor = all(float(ro["advantages"].abs().max().item()) < 1e-8 for ro in rollouts)

            if not skip_actor:
                for epoch in range(ppo_epochs):
                    ep_loss = 0.0
                    for mb_start in range(0, len(rollouts), mini_batch_size):
                        mb = rollouts[mb_start : mb_start + mini_batch_size]
                        policy_optimizer.zero_grad(set_to_none=True)
                        for ro in mb:
                            w = 1.0 / len(mb)
                            in_ids = ro["input_ids"].to(device)
                            a_mask = ro["attention_mask"].to(device)
                            p_ids = position_ids_from_mask(a_mask)
                            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, cache_enabled=False):
                                out = model(input_ids=in_ids, attention_mask=a_mask, position_ids=p_ids, use_cache=False)
                                start = ro["prompt_width"] - 1
                                logits = out.logits[:, start : start + ro["length"]]
                                new_lp = sequence_log_probs(logits, ro["completions"].to(device), temperature=1.0)
                            old_lp = ro["old_log_probs"].to(device)
                            ratio = torch.exp(new_lp - old_lp)
                            m_gpu = ro["mask"].to(device)
                            clipped_tokens_total += int(((ratio[m_gpu] - 1.0).abs() > clip_epsilon).sum().item())
                            if epoch == 0 and mb_start == 0:
                                err = float((ratio[m_gpu] - 1.0).abs().max().item())
                                if not torch.isfinite(ratio[m_gpu]).all() or err > ratio_tolerance:
                                    raise RuntimeError(f"Unchanged-policy ratio error too large: {err:.6g}")
                            ppo_l = actor_surrogate_loss(ratio, ro["advantages"].to(device), m_gpu, clip_epsilon, loss_norm=loss_norm)
                            (w * ppo_l).backward()
                            ep_loss += (w / (len(rollouts) / mini_batch_size)) * float(ppo_l.item())
                        gnorm = float(clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True).item())
                        pre_clip_gnorms.append(gnorm)
                        policy_optimizer.step()
                    actor_loss_sum += ep_loss
            upd_s = time.monotonic() - t_upd
            step_s = time.monotonic() - t_step

            token_count += total_actions
            mean_len = total_actions / len(rollouts)
            trunc_rate = sum(1 for ro in rollouts if ro["finish_reason"] == "length") / len(rollouts)
            loop_rate = sum(1 for ro in rollouts if ro["is_loop"]) / len(rollouts)
            clip_frac = clipped_tokens_total / max(1, total_actions * ppo_epochs)
            pre_gnorm = sum(pre_clip_gnorms) / max(1, len(pre_clip_gnorms))
            gclip_hit = sum(1 for g in pre_clip_gnorms if g > 1.0) / max(1, len(pre_clip_gnorms))

            rec = {
                "step": step,
                "generated_tokens": token_count,
                "batch_tokens": total_actions,
                "train/reward": reward_seq_mean,
                "train/reward_seq_mean": reward_seq_mean,
                "train/baseline_seq_mean": baseline_seq_mean,
                "train/reward_tok_mean": reward_tok_mean,
                "train/baseline_tok_mean": baseline_tok_mean,
                "train/mean_length": mean_len,
                "train/truncation_rate": trunc_rate,
                "train/loop_rate": loop_rate,
                "train/clip_fraction": clip_frac,
                "train/actor_loss": actor_loss_sum / max(1, ppo_epochs),
                "train/critic_loss": critic_loss_val,
                "critic/ev_early": ev_early,
                "critic/ev_mid": ev_mid,
                "critic/ev_late": ev_late,
                "critic/bf16_sat_frac": bf16_sat_frac,
                "actor/pre_clip_grad_norm": pre_gnorm,
                "actor/grad_clip_hit_frac": gclip_hit,
                "dr_grpo/zero_group_frac": zero_group_frac,
                **poise_diag,
                "verify/error_rate": verify_errors / max(1, len(rollouts)),
                "sync/vllm_median_abs_dev": sync_med,
                "sync/tis_frac_gt2": tis_gt2_count / max(1, tis_total_count),
                "perf/step_s": step_s,
                "perf/gen_s": gen_s,
                "perf/fwd_s": fwd_s,
                "perf/upd_s": upd_s,
                "perf/verify_s": ver_s,
                "perf/sync_s": sync_s,
                "perf/gen_tok_per_s": total_actions / max(0.1, gen_s),
                "perf/peak_gpu_gb": torch.cuda.max_memory_allocated() / (1024**3),
            }
            with metrics_file.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")
            wandb.log(rec, step=step)

            print(
                f"[{run_name} s{step:03d} | {token_count/1e6:5.2f}M] rew={reward_seq_mean:.3f} base_seq={baseline_seq_mean:.3f} "
                f"len={mean_len:.0f} trunc={trunc_rate*100:.1f}% ev=({ev_early:+.2f}/{ev_mid:+.2f}/{ev_late:+.2f}) "
                f"gnorm={pre_gnorm:.0f} clip={clip_frac*100:.2f}% gen={total_actions/max(0.1,gen_s):.0f}tok/s ({step_s:.1f}s)",
                flush=True,
            )

            # Save milestones (1M, 5M) and periodic auto-resume checkpoint (`latest`)
            if not saved_1m and token_count >= 1_000_000:
                saved_1m = True
                _save_ckpt("tok_1M")
            if not saved_5m and token_count >= 5_000_000:
                saved_5m = True
                _save_ckpt("tok_5M")
            if token_count >= next_save_tokens:
                next_save_tokens = token_count + save_every_tokens
                _save_ckpt("latest")

        _save_ckpt("latest")
        _save_ckpt("final")
    finally:
        run.finish()

    return {
        "run_name": run_name,
        "critic": critic,
        "thinking": thinking,
        "steps": step,
        "generated_tokens": token_count,
        "elapsed_s": round(time.monotonic() - t_train_start, 1),
        "final_adapter_rel_path": f"runs/{run_name}/final",
    }


# ---------------------------------------------------------------------------
# 4. Fast Merged-LoRA B200 Evaluator (all benchmarks in ONE warm container!)
# ---------------------------------------------------------------------------

@app.function(
    image=gpu_image,
    gpu="B200",
    cpu=2,
    memory=32768,
    timeout=60 * 60 * 2,
    volumes={"/vol": vol},
    secrets=[wandb_secret],
)
def eval_dapo_checkpoint(
    label: str,
    adapter_rel_path: str | None = None,
    thinking: bool = False,
    suite: str = "greedy4",
    wandb_group: str = "dapo-4b-base-eval",
) -> dict[str, Any]:
    """Evaluate one checkpoint (Base or LoRA) on DAPO math benchmarks using fast merged-LoRA B200 vLLM.

    Suites:
      - `greedy4`: Tanmay exact parity (`dapo_val` 200, `math500` 500, `aime24` 30, `aime25` 30; greedy, n=1, 16k cap)
      - `dapo_val_s4`: In-domain sampled check (`dapo_val` 200; T=0.6, top_p=0.95, top_k=20, avg@4 + pass@k, 16k cap)
      - `sampled_aime`: Low-noise AIME check (`aime24` 30, `aime25` 30, `aime26` 30; T=0.6, top_p=0.95, avg@16 + pass@k, 16k cap)
      - `fast_math`: `dapo_val` (avg@4) + `aime24/25/26` (avg@16) at T=0.6, top_p=0.95, 16k cap
      - `mature_eval`: Full 6-benchmark `16k` thinking suite (`dapo_val@4`, `olympiad_math@4`, `aime24/25/26@16`, `gpqa_diamond@4`) w/ unbiased `pass@k`
    """
    import torch
    import vllm
    import wandb
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams

    vol.reload()
    os.environ["HF_HOME"] = "/tmp/hf_cache"
    os.environ["HF_HUB_OFFLINE"] = "1"

    out_dir = Path(f"/vol/evals/dapo_17k/{label}/{suite}")
    summ_file = out_dir / "summary.json"
    if summ_file.is_file():
        print(f"[dapo-eval cache] {label}/{suite} already scored!", flush=True)
        return json.loads(summ_file.read_text())

    if thinking:
        base_model_dir = Path(f"/vol/models/qwen3_4b_{QWEN3_4B_REV[:12]}")
        stop_ids = [QWEN3_EOS_ID]
    else:
        base_model_dir = Path(f"/vol/models/qwen3_4b_base_{QWEN3_4B_BASE_REV[:12]}")
        stop_ids = None

    tokenizer = AutoTokenizer.from_pretrained(str(base_model_dir), use_fast=True, trust_remote_code=True)
    if stop_ids is None:
        stop_ids = [tokenizer.eos_token_id]

    if suite == "greedy4":
        plan = [
            ("dapo_val", 1, 0.0, 1.0, -1),
            ("math500", 1, 0.0, 1.0, -1),
            ("aime24", 1, 0.0, 1.0, -1),
            ("aime25", 1, 0.0, 1.0, -1),
        ]
    elif suite == "sampled_aime":
        tk = 20 if thinking else -1
        plan = [
            ("aime24", 16, 0.6, 0.95, tk),
            ("aime25", 16, 0.6, 0.95, tk),
            ("aime26", 16, 0.6, 0.95, tk),
        ]
    elif suite == "fast_math":
        tk = 20 if thinking else -1
        plan = [
            ("dapo_val", 4, 0.6, 0.95, tk),
            ("aime24", 16, 0.6, 0.95, tk),
            ("aime25", 16, 0.6, 0.95, tk),
            ("aime26", 16, 0.6, 0.95, tk),
        ]
    elif suite == "dapo_val_s4":
        tk = 20 if thinking else -1
        plan = [("dapo_val", 4, 0.6, 0.95, tk)]
    elif suite == "mature_eval":
        tk = 20 if thinking else -1
        plan = [
            ("dapo_val", 4, 0.6, 0.95, tk),
            ("olympiad_math", 4, 0.6, 0.95, tk),
            ("aime24", 16, 0.6, 0.95, tk),
            ("aime25", 16, 0.6, 0.95, tk),
            ("aime26", 16, 0.6, 0.95, tk),
            ("gpqa_diamond", 4, 0.6, 0.95, tk),
        ]
    else:
        raise ValueError(f"Unknown eval suite: {suite}")

    merged_dir: Path | None = None
    serve_path = str(base_model_dir)
    if adapter_rel_path:
        adapter_dir = Path("/vol") / adapter_rel_path
        assert (adapter_dir / "adapter_config.json").is_file(), f"Missing adapter at {adapter_dir}"
        merged_dir = Path(f"/tmp/dapo_merged_{label}_{suite}")
        if merged_dir.exists():
            shutil.rmtree(merged_dir)
        t_m = time.monotonic()
        bm = AutoModelForCausalLM.from_pretrained(str(base_model_dir), torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
        mm = PeftModel.from_pretrained(bm, str(adapter_dir)).merge_and_unload()
        mm.save_pretrained(str(merged_dir))
        tokenizer.save_pretrained(str(merged_dir))
        del mm, bm
        gc.collect()
        print(f"[dapo-eval {label}/{suite}] Merged LoRA in {time.monotonic()-t_m:.1f}s", flush=True)
        serve_path = str(merged_dir)

    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {"label": label, "suite": suite, "thinking": thinking, "vllm_version": vllm.__version__, "benchmarks": {}}

    try:
        llm = LLM(
            model=serve_path,
            skip_tokenizer_init=True,
            dtype="bfloat16",
            max_model_len=20480,
            enable_prefix_caching=True,
            gpu_memory_utilization=0.90,
            max_num_seqs=256,
            disable_log_stats=True,
        )
        for bname, n_samples, temp, top_p, top_k in plan:
            u16k_path = Path(f"/vol/unified_16k_data/{bname}.jsonl")
            dapo_path = DAPO_DATA_DIR / f"{bname}.jsonl"
            src_path = u16k_path if (bname in {"olympiad_math", "gpqa_diamond"} and u16k_path.is_file()) else dapo_path
            assert src_path.is_file(), f"Missing benchmark file for {bname} (checked {src_path})"
            b_rows = [json.loads(l) for l in src_path.read_text().splitlines() if l.strip()]
            b_kind = "gpqa" if bname == "gpqa_diamond" else "math"
            p_ids_list = []
            for r in b_rows:
                if "messages" in r and thinking:
                    p_txt = tokenizer.apply_chat_template(
                        r["messages"],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=True,
                    )
                elif thinking:
                    p_txt = tokenizer.apply_chat_template(
                        format_thinking_math_messages(r["problem"]),
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=True,
                    )
                else:
                    p_txt = format_base_math_prompt(r["problem"])
                p_ids = tokenizer.encode(p_txt, add_special_tokens=False)[:4096]
                p_ids_list.append(p_ids)

            sp_kwargs: dict[str, Any] = {
                "n": n_samples,
                "temperature": temp,
                "top_p": top_p,
                "max_tokens": 16384,
                "seed": 42,
                "stop_token_ids": stop_ids,
            }
            if top_k > 0:
                sp_kwargs["top_k"] = top_k
            t_b = time.monotonic()
            outputs = llm.generate([{"prompt_token_ids": p} for p in p_ids_list], sampling_params=SamplingParams(**sp_kwargs), use_tqdm=False)

            payloads = []
            gen_meta = []
            tot_tok = 0
            for row, req_out in zip(b_rows, outputs):
                samples = []
                for s_idx, o in enumerate(req_out.outputs):
                    t_ids = list(o.token_ids)
                    tot_tok += len(t_ids)
                    comp = tokenizer.decode(t_ids, skip_special_tokens=True)
                    samples.append({
                        "sample_idx": s_idx,
                        "tokens": len(t_ids),
                        "finish_reason": o.finish_reason,
                        "is_loop": detect_repetition_loop(t_ids, finish_reason=o.finish_reason),
                    })
                    item_p: dict[str, Any] = {
                        "index": row["index"],
                        "sample_idx": s_idx,
                        "completion": comp,
                        "kind": b_kind,
                        "gold": row.get("gold") or row.get("gold_answer") or (row.get("gold_answers") or [""])[0],
                    }
                    if row.get("gold_answers"):
                        item_p["gold_answers"] = row["gold_answers"]
                    payloads.append(item_p)
                gen_meta.append({"index": row["index"], "id": row["id"], "samples": samples})
            gen_elapsed = time.monotonic() - t_b

            # Grade on isolated gVisor CPU workers
            n_ch = min(len(payloads), 16)
            chunks = [payloads[i::n_ch] for i in range(n_ch)]
            scored_chunks = list(score_dapo_math_chunk.map(chunks, kwargs={"strip_think": thinking}))
            s_map = {(r["index"], r["sample_idx"]): (float(r["score"]), r["error"]) for ch in scored_chunks for r in ch}

            all_ex, all_tr, all_lp, all_len, fin_ex = [], [], [], [], []
            errs = 0
            per_prob = []
            for rec in gen_meta:
                p_ex = []
                for s in rec["samples"]:
                    sc, err = s_map[(rec["index"], s["sample_idx"])]
                    ex = 1.0 if sc >= 1.0 - 1e-6 else 0.0
                    s["exact"] = ex
                    if err is not None:
                        errs += 1
                    p_ex.append(ex)
                    all_ex.append(ex)
                    is_tr = s["finish_reason"] == "length"
                    all_tr.append(1.0 if is_tr else 0.0)
                    all_lp.append(1.0 if s["is_loop"] else 0.0)
                    all_len.append(s["tokens"])
                    if not is_tr:
                        fin_ex.append(ex)
                per_prob.append({"index": rec["index"], "id": rec["id"], "avg_exact": sum(p_ex) / len(p_ex), "samples_meta": rec["samples"]})

            with (out_dir / f"{bname}_scored.jsonl").open("w", encoding="utf-8") as sf:
                for pp in per_prob:
                    sf.write(json.dumps(pp) + "\n")

            pk_dict = compute_pass_at_k_dict(per_prob, n_samples)
            b_summ = {
                "n_problems": len(b_rows),
                "n_samples": n_samples,
                "acc": round(100.0 * sum(all_ex) / max(1, len(all_ex)), 2),
                "pass_at_k": pk_dict,
                "fin_acc": round(100.0 * sum(fin_ex) / max(1, len(fin_ex)), 2),
                "mean_tokens": round(statistics.mean(all_len), 1) if all_len else 0.0,
                "trunc_rate": round(100.0 * sum(all_tr) / max(1, len(all_tr)), 2),
                "loop_rate": round(100.0 * sum(all_lp) / max(1, len(all_lp)), 2),
                "errors": errs,
                "tok_per_s": round(tot_tok / max(0.1, gen_elapsed), 0),
            }
            results["benchmarks"][bname] = b_summ
            pk_str = "/".join(f"@{k}={v:.1f}%" for k, v in ((int(kk.split("@")[1]), vv) for kk, vv in pk_dict.items()))
            print(
                f"[dapo-eval {label}/{suite}/{bname}] acc={b_summ['acc']:.2f}% (pass[{pk_str}], fin={b_summ['fin_acc']:.1f}%, "
                f"len={b_summ['mean_tokens']:.0f}, trunc={b_summ['trunc_rate']:.1f}%, loop={b_summ['loop_rate']:.1f}%, "
                f"err={errs}, {b_summ['tok_per_s']:.0f} tok/s)",
                flush=True,
            )
    finally:
        if merged_dir is not None and merged_dir.exists():
            shutil.rmtree(merged_dir, ignore_errors=True)

    results["elapsed_s"] = round(time.monotonic() - t0, 1)
    summ_file.write_text(json.dumps(results, indent=2))
    vol.commit()

    run = wandb.init(project=WANDB_PROJECT, name=f"dapo-eval-{label}-{suite}", group=wandb_group, job_type="dapo-eval")
    log_d = {}
    for bname, bs in results["benchmarks"].items():
        log_d[f"eval/{suite}/{bname}_acc"] = bs["acc"]
        for pk_k, pk_v in (bs.get("pass_at_k") or {}).items():
            log_d[f"eval/{suite}/{bname}_{pk_k.replace('@', '_at_')}"] = pk_v
        log_d[f"eval/{suite}/{bname}_len"] = bs["mean_tokens"]
        log_d[f"eval/{suite}/{bname}_trunc"] = bs["trunc_rate"]
        log_d[f"eval/{suite}/{bname}_errors"] = bs["errors"]
    wandb.log(log_d)
    run.finish()
    return results


# ---------------------------------------------------------------------------
# 5. Detached Cloud Orchestrators (survive laptop/machine disconnect!)
# ---------------------------------------------------------------------------

@app.function(image=prep_image, cpu=2, memory=4096, timeout=60 * 60 * 8, volumes={"/vol": vol})
def run_stage0_remote(thinking: bool = True) -> dict[str, Any]:
    """Stage 0: Prep DAPO-Math-17k, cache model (+ EAGLE-3), run Base parity check (reusing cached Base OOD!)."""
    manifest = prepare_dapo_assets.remote(include_thinking_model=thinking)
    lbl = "dapo_base_qwen3_4b_thinking" if thinking else "dapo_base_qwen3_4b_base"
    e_grp = "dapo-4b-thinking-eval" if thinking else "dapo-4b-base-eval"
    # Base Olympiad/AIME'24-'26/GPQA are ALREADY cached at /vol/evals/unified_16k/base/ — reuse for $0!
    ev_suite = "dapo_val_s4" if thinking else "sampled_aime"
    greedy = eval_dapo_checkpoint.remote(label=lbl, adapter_rel_path=None, thinking=thinking, suite="greedy4", wandb_group=e_grp)
    sampled = eval_dapo_checkpoint.remote(label=lbl, adapter_rel_path=None, thinking=thinking, suite=ev_suite, wandb_group=e_grp)
    cached_base_u16k: dict[str, Any] = {}
    if thinking:
        vol.reload()
        for ub in ("olympiad_math", "aime_24", "aime_25", "aime_26", "gpqa_diamond"):
            sf = Path(f"/vol/evals/unified_16k/base/{ub}/summary.json")
            if sf.is_file():
                cached_base_u16k[ub] = json.loads(sf.read_text())["avg_at_k_exact"]
    return {
        "thinking": thinking,
        "manifest": manifest["counts"],
        "greedy4": greedy["benchmarks"],
        ev_suite: sampled["benchmarks"],
        "cached_base_u16k_reused_free": cached_base_u16k,
    }


@app.function(image=prep_image, cpu=2, memory=4096, timeout=60 * 60 * 10, volumes={"/vol": vol})
def run_stage1_mlc_remote(
    thinking: bool = True,
    batch_size: int = 32,
    mini_batch_size: int = 8,
    seed: int = 42,
    token_budget: int = 10_000_000,
    loss_norm: float = 0.0,
) -> dict[str, Any]:
    """Stage 1: Mean MLC-PPO on DAPO-Math-17K (Qwen3-4B thinking ON + EAGLE-3, bs=32/mb=8, seed=42)."""
    prepare_dapo_assets.remote(include_thinking_model=thinking)
    prefix = "dapo_think" if thinking else "dapo_base"
    w_grp = "dapo-4b-thinking-stage1" if thinking else "dapo-4b-base-stage1"
    e_grp = "dapo-4b-thinking-eval" if thinking else "dapo-4b-base-eval"
    name = f"{prefix}_mean_mcpo_{token_budget//1_000_000}m_bs{batch_size}_mb{mini_batch_size}_s{seed}"
    tr = train_dapo_arm.remote(
        run_name=name,
        critic="mean_mcpo",
        thinking=thinking,
        token_budget=token_budget,
        batch_size=batch_size,
        mini_batch_size=mini_batch_size,
        loss_norm=loss_norm,
        seed=seed,
        wandb_group=w_grp,
    )
    ev_suite = "mature_eval" if thinking else "sampled_aime"
    eval_handles: dict[str, Any] = {}
    for tag in ("tok_1M", "tok_5M", "final"):
        eval_handles[f"{name}__{tag}__greedy4"] = eval_dapo_checkpoint.spawn(
            label=f"{name}_{tag}", adapter_rel_path=f"runs/{name}/{tag}", thinking=thinking, suite="greedy4", wandb_group=e_grp
        )
    eval_handles[f"{name}__final__{ev_suite}"] = eval_dapo_checkpoint.spawn(
        label=f"{name}_final", adapter_rel_path=f"runs/{name}/final", thinking=thinking, suite=ev_suite, wandb_group=e_grp
    )
    eval_res = {k: h.get()["benchmarks"] for k, h in eval_handles.items()}
    out = {"thinking": thinking, "train": {name: tr}, "eval": eval_res}
    out_path = Path(f"/vol/evals/dapo_17k/{prefix}_stage1_summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    vol.commit()
    return out


@app.function(image=prep_image, cpu=2, memory=4096, timeout=60 * 60 * 10, volumes={"/vol": vol})
def run_stage2_remote(
    thinking: bool = True,
    batch_size: int = 32,
    mini_batch_size: int = 8,
    seed: int = 42,
    token_budget: int = 10_000_000,
    loss_norm: float = 0.0,
) -> dict[str, Any]:
    """Stage 2 (Required): Run prompt_v0, batch_loo, dr_grpo (G=4), final_head, and poise_l19 in parallel + mature 16k evals."""
    prepare_dapo_assets.remote(include_thinking_model=thinking)
    prefix = "dapo_think" if thinking else "dapo_base"
    w_grp = "dapo-4b-thinking-stage2" if thinking else "dapo-4b-base-stage2"
    e_grp = "dapo-4b-thinking-eval" if thinking else "dapo-4b-base-eval"
    critics = ["prompt_v0", "batch_loo", "dr_grpo", "final_head", "poise_l19"]
    train_handles = {}
    for c in critics:
        name = f"{prefix}_{c}_{token_budget//1_000_000}m_bs{batch_size}_mb{mini_batch_size}_s{seed}"
        train_handles[name] = train_dapo_arm.spawn(
            run_name=name,
            critic=c,
            thinking=thinking,
            token_budget=token_budget,
            batch_size=batch_size,
            mini_batch_size=mini_batch_size,
            group_size=4,
            loss_norm=loss_norm,
            seed=seed,
            wandb_group=w_grp,
        )
    train_res = {name: h.get() for name, h in train_handles.items()}

    ev_suite = "mature_eval" if thinking else "sampled_aime"
    eval_handles: dict[str, Any] = {}
    for name in train_handles:
        for tag in ("tok_5M", "final"):
            eval_handles[f"{name}__{tag}__greedy4"] = eval_dapo_checkpoint.spawn(
                label=f"{name}_{tag}", adapter_rel_path=f"runs/{name}/{tag}", thinking=thinking, suite="greedy4", wandb_group=e_grp
            )
        eval_handles[f"{name}__final__{ev_suite}"] = eval_dapo_checkpoint.spawn(
            label=f"{name}_final", adapter_rel_path=f"runs/{name}/final", thinking=thinking, suite=ev_suite, wandb_group=e_grp
        )
    eval_res = {k: h.get()["benchmarks"] for k, h in eval_handles.items()}
    out = {"thinking": thinking, "train": train_res, "eval": eval_res}
    out_path = Path(f"/vol/evals/dapo_17k/{prefix}_stage2_summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    vol.commit()
    return out


@app.local_entrypoint()
def main(
    mode: str = "stage0",
    critic: str = "mean_mcpo",
    thinking: bool = True,
    token_budget: int = 10_000_000,
    batch_size: int = 32,
    mini_batch_size: int = 8,
    loss_norm: float = 0.0,
    seed: int = 42,
    run_name: str = "",
) -> None:
    if mode == "stage0":
        res = run_stage0_remote.remote(thinking=thinking)
        print("\n=== DAPO STAGE 0 (PREP + BASE PARITY) ===\n", json.dumps(res, indent=2), flush=True)
        return
    if mode == "stage1":
        res = run_stage1_mlc_remote.remote(
            thinking=thinking, batch_size=batch_size, mini_batch_size=mini_batch_size, seed=seed, token_budget=token_budget, loss_norm=loss_norm
        )
        print("\n=== DAPO STAGE 1 (MEAN MLC-PPO) ===\n", json.dumps(res, indent=2), flush=True)
        return
    if mode == "stage2":
        res = run_stage2_remote.remote(
            thinking=thinking, batch_size=batch_size, mini_batch_size=mini_batch_size, seed=seed, token_budget=token_budget, loss_norm=loss_norm
        )
        print("\n=== DAPO STAGE 2 (prompt_v0 / batch_loo / dr_grpo / final_head / poise_l19) ===\n", json.dumps(res, indent=2), flush=True)
        return
    if mode == "single":
        prepare_dapo_assets.remote(include_thinking_model=thinking)
        rname = run_name or f"dapo_{'think' if thinking else 'base'}_{critic}_{token_budget//1_000_000}m_bs{batch_size}_mb{mini_batch_size}_s{seed}"
        tr = train_dapo_arm.remote(
            run_name=rname,
            critic=critic,
            thinking=thinking,
            token_budget=token_budget,
            batch_size=batch_size,
            mini_batch_size=mini_batch_size,
            loss_norm=loss_norm,
            seed=seed,
            wandb_group="dapo-4b-thinking" if thinking else "dapo-4b-base",
        )
        e_grp = "dapo-4b-thinking-eval" if thinking else "dapo-4b-base-eval"
        ev_g = eval_dapo_checkpoint.remote(label=f"{rname}_final", adapter_rel_path=f"runs/{rname}/final", thinking=thinking, suite="greedy4", wandb_group=e_grp)
        ev_s = eval_dapo_checkpoint.remote(
            label=f"{rname}_final",
            adapter_rel_path=f"runs/{rname}/final",
            thinking=thinking,
            suite="mature_eval" if thinking else "sampled_aime",
            wandb_group=e_grp,
        )
        print("\n=== DAPO SINGLE RUN COMPLETE ===\n", json.dumps({"train": tr, "greedy4": ev_g["benchmarks"], "sampled": ev_s["benchmarks"]}, indent=2), flush=True)
        return
    raise ValueError(f"Unknown mode={mode}; choose stage0 | stage1 | stage2 | single")
