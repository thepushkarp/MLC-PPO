"""Slurm-native single-GPU B200 RLVR trainer for GURU (exact Modal parity, zero Modal/W&B)."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modal_exp.common import detect_repetition_loop
from modal_exp.slurm.critic_heads import (
    LogitSumLinearRidge,
    NEW_CRITIC_NAMES,
    StreamingLayerTap,
    StreamingRidgeTap,
    build_new_critic,
    compute_rich_critic_diagnostics,
    critic_tap_mode,
    forward_new_critic,
    token_weighted_bce_with_logits,
)
from modal_exp.slurm.models import (
    MODEL_SPECS,
    build_vllm_speculative_config,
    get_model_spec,
    load_model_tokenizer,
    render_thinking_prompt,
    resolve_stop_token_ids,
)
from modal_exp.slurm.paths import (
    POISE_OPT_DIR,
    RUNS_DIR,
    WORK_DIR,
    PreemptionMonitor,
    atomic_write_json,
)
from modal_exp.slurm.verifiers import score_guru_items


def critic_loss_variant(
    baseline,
    head_values,
    returns,
    mask,
    auxiliary_weight: float,
    reduction: str = "seq_mean",
    token_weights=None,
    global_denom: float | None = None,
):
    import torch
    import torch.nn.functional as F

    eps = 1e-6
    with torch.autocast(device_type="cuda", enabled=False):
        baseline = baseline.float().clamp(eps, 1.0 - eps)
        head_values = head_values.float().clamp(eps, 1.0 - eps)
        returns = returns.float()
        if bool(((returns < -1e-5) | (returns > 1.0 + 1e-5)).any().item()):
            raise ValueError(f"Critic BCE requires returns in [0, 1], got {returns.tolist()}")
        returns = returns.clamp(0.0, 1.0)
        targets = returns.unsqueeze(-1).expand_as(baseline)
        head_targets = returns[:, None, None].expand_as(head_values)

        per_token = F.binary_cross_entropy(baseline, targets, reduction="none")
        head_loss = F.binary_cross_entropy(head_values, head_targets, reduction="none").mean(dim=-1)

        w = mask.to(per_token.dtype)
        if reduction == "seq_mean":
            denom = w.sum(dim=1).clamp_min(1.0)
            main = ((per_token * w).sum(dim=1) / denom).mean()
            aux = ((head_loss * w).sum(dim=1) / denom).mean()
        elif reduction == "token_sum":
            denom = max(float(global_denom), 1.0) if global_denom is not None else w.sum().clamp_min(1.0)
            main = (per_token * w).sum() / denom
            aux = (head_loss * w).sum() / denom
        elif reduction == "vosb_sum":
            assert token_weights is not None
            tw = token_weights.float() * w
            denom = max(float(global_denom), 1e-6) if global_denom is not None else tw.sum().clamp_min(1e-6)
            main = (per_token * tw).sum() / denom
            aux = (head_loss * tw).sum() / denom
        else:
            raise ValueError(f"Unknown critic_reduction: {reduction}")
        return main + auxiliary_weight * aux


def compute_batch_loo_baselines(rewards: list[float]) -> list[float]:
    n = len(rewards)
    if n < 2:
        return [0.0] * n
    total = sum(rewards)
    return [(total - r) / (n - 1) for r in rewards]


def compute_dr_grpo_baselines(rewards: list[float], group_size: int = 4) -> tuple[list[float], float]:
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


def compute_segment_explained_variance(rollouts: list[dict[str, Any]]) -> tuple[float, float, float]:
    if len(rollouts) < 2:
        return 0.0, 0.0, 0.0
    rets = [float(ro["reward"]) for ro in rollouts]
    mean_r = sum(rets) / len(rets)
    var_r = sum((r - mean_r) ** 2 for r in rets) / len(rets)
    if var_r < 1e-8:
        return 0.0, 0.0, 0.0
    seg_preds: list[list[float]] = [[], [], []]
    for ro in rollouts:
        b = ro["baseline"][0].detach().float()
        t_len = int(b.shape[0])
        c1 = max(1, t_len // 3)
        c2 = max(c1, (2 * t_len) // 3)
        seg_preds[0].append(float(b[:c1].mean().item()))
        seg_preds[1].append(float(b[c1:c2].mean().item()) if c2 > c1 else float(b[c1 - 1].item()))
        seg_preds[2].append(float(b[c2:].mean().item()) if t_len > c2 else float(b[-1].item()))
    evs: list[float] = []
    for preds in seg_preds:
        res = [r - p for r, p in zip(rets, preds)]
        mean_res = sum(res) / len(res)
        var_res = sum((x - mean_res) ** 2 for x in res) / len(res)
        evs.append(1.0 - (var_res / var_r))
    return evs[0], evs[1], evs[2]


def actor_surrogate_loss(ratio, advantages, mask, clip_eps: float, tis_weights=None):
    import torch

    loss = -torch.minimum(ratio * advantages, ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * advantages)
    if tis_weights is not None:
        loss = loss * tis_weights
    return (loss * mask).sum() / mask.shape[0]


def sequence_log_probs_and_stats(logits, tokens, temperature: float = 1.0, need_entropy: bool = False, need_vosb: bool = False):
    import torch
    from torch.utils.checkpoint import checkpoint

    def _chunk_lp(chunk_logits, chunk_tokens):
        lp = torch.log_softmax(chunk_logits.float() / temperature, dim=-1)
        return lp.gather(-1, chunk_tokens.unsqueeze(-1)).squeeze(-1)

    lps = []
    entropies = [] if need_entropy else None
    vosb_ws = [] if need_vosb else None

    for start in range(0, logits.shape[1], 256):
        x = logits[:, start : start + 256]
        y = tokens[:, start : start + 256]
        if torch.is_grad_enabled() and x.requires_grad:
            assert not (need_entropy or need_vosb)
            lps.append(checkpoint(_chunk_lp, x, y, use_reentrant=False))
        else:
            log_p = torch.log_softmax(x.float() / temperature, dim=-1)
            tok_lp = log_p.gather(-1, y.unsqueeze(-1)).squeeze(-1)
            lps.append(tok_lp)
            if need_entropy or need_vosb:
                p = log_p.exp()
                if need_entropy:
                    entropies.append(-(p * log_p).sum(dim=-1))
                if need_vosb:
                    p_y = tok_lp.exp()
                    l2_sq = (p * p).sum(dim=-1)
                    vosb_ws.append((1.0 - 2.0 * p_y + l2_sq).clamp_min(0.0))

    lp_all = torch.cat(lps, dim=1)
    ent_all = torch.cat(entropies, dim=1) if entropies is not None else None
    vosb_all = torch.cat(vosb_ws, dim=1) if vosb_ws is not None else None
    return lp_all, ent_all, vosb_all


def position_ids_from_mask(attention_mask):
    return (attention_mask.long().cumsum(dim=-1) - 1).masked_fill(attention_mask == 0, 0)


def disable_dropout(model) -> None:
    import torch

    names = (
        "attention_dropout", "attention_dropout_prob", "attention_probs_dropout_prob",
        "attn_dropout", "attn_pdrop", "resid_pdrop", "embd_pdrop", "dropout_rate", "dropout",
    )
    for module in model.modules():
        if isinstance(module, torch.nn.modules.dropout._DropoutNd):
            module.p = 0.0
        for name in names:
            val = getattr(module, name, None)
            if isinstance(val, float) and val != 0.0:
                setattr(module, name, 0.0)


def split_reasoning_answer_entropy(ent_1d, token_ids: list[int], think_end_id: int | None) -> tuple[float, float, float]:
    n = len(token_ids)
    if n == 0:
        return 0.0, 0.0, 0.0
    vals = ent_1d[:n].float().cpu().tolist()
    out_mean = sum(vals) / n
    split_idx = None
    if think_end_id is not None:
        for i, tid in enumerate(token_ids):
            if tid == think_end_id:
                split_idx = i
                break
    if split_idx is None:
        return out_mean, out_mean, 0.0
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
    def __init__(self, bootstrap_steps: int = 16, refit_every: int = 1, min_fit_rows: int = 16, seed: int = 42):
        from poise.estimator import EstimatorFitConfig, FeatureBuilderConfig

        poise_cfg_dir = POISE_OPT_DIR / "src/poise/config"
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
        self.buffer_limits = {"math": 4096, "code": 3072, "other": 3072}
        self.buffers: dict[str, list[list[dict[str, Any]]]] = {"math": [], "code": [], "other": []}
        self.row_counts: dict[str, int] = {"math": 0, "code": 0, "other": 0}
        self.estimators: dict[str, Any] = {"math": None, "code": None, "other": None}
        self.observed_steps: dict[str, int] = {"math": 0, "code": 0, "other": 0}
        self.retrain_counts: dict[str, int] = {"math": 0, "code": 0, "other": 0}
        self.last_fit_info: dict[str, dict[str, Any]] = {}

    def compute_baselines_and_update(
        self,
        step: int,
        rows_meta: list[dict[str, Any]],
        rewards: list[float],
        prompt_vecs: list[Any],
        response_vecs: list[Any],
        scalar_dicts: list[dict[str, float]],
    ) -> tuple[list[float], dict[str, float]]:
        import torch
        from poise.core import compute_group_targets_and_cross_baselines
        from poise.domain_estimator_bank import domain_from_data_source
        from poise.estimator import fit_estimator

        n = len(rows_meta)
        assert n % 2 == 0
        domains = [domain_from_data_source(r["data_source"]) for r in rows_meta]

        feat_rows = []
        uid_to_indices: dict[str, list[int]] = {}
        for i in range(n):
            uid = f"step{step}_g{i // 2}"
            uid_to_indices.setdefault(uid, []).append(i)
            feat_rows.append({
                "uid": uid,
                "domain": domains[i],
                "prompt_hidden": prompt_vecs[i],
                "response_hidden": response_vecs[i],
                "response_features": scalar_dicts[i],
            })

        preds = [0.0] * n
        used_estimator = [False] * n
        for i in range(n):
            dom = domains[i]
            est = self.estimators[dom]
            if step > self.bootstrap_steps and est is not None:
                preds[i] = float(
                    est.predict_value(
                        prompt_hidden=feat_rows[i]["prompt_hidden"],
                        response_hidden=feat_rows[i]["response_hidden"],
                        response_features=feat_rows[i]["response_features"],
                    )
                )
                used_estimator[i] = True

        targets_t, cross_b_t = compute_group_targets_and_cross_baselines(
            reward_sums=torch.tensor(rewards, dtype=torch.float32),
            value_predictions=torch.tensor(preds, dtype=torch.float32),
            uid_to_indices=uid_to_indices,
            group_size=2,
            target_mode=self.fit_config.target_mode,
        )

        baselines = [0.0] * n
        used_est_count = 0
        for uid, idxs in uid_to_indices.items():
            i0, i1 = idxs
            if used_estimator[i0] and used_estimator[i1]:
                baselines[i0] = float(cross_b_t[i0].item())
                baselines[i1] = float(cross_b_t[i1].item())
                used_est_count += 2
            else:
                baselines[i0] = float(rewards[i1])
                baselines[i1] = float(rewards[i0])

        by_dom_groups: dict[str, list[list[dict[str, Any]]]] = {"math": [], "code": [], "other": []}
        for uid, idxs in uid_to_indices.items():
            dom = domains[idxs[0]]
            grp = []
            for idx in idxs:
                row_copy = dict(feat_rows[idx])
                row_copy["target"] = float(targets_t[idx].item())
                row_copy["reward"] = float(rewards[idx])
                grp.append(row_copy)
            by_dom_groups[dom].append(grp)

        for dom, groups in by_dom_groups.items():
            if not groups:
                continue
            self.observed_steps[dom] += 1
            for grp in groups:
                self.buffers[dom].append(grp)
                self.row_counts[dom] += len(grp)
            while self.buffers[dom] and self.row_counts[dom] > self.buffer_limits[dom]:
                removed = self.buffers[dom].pop(0)
                self.row_counts[dom] -= len(removed)

            should_fit = self.row_counts[dom] >= self.min_fit_rows and (
                (self.estimators[dom] is None and step >= self.bootstrap_steps)
                or (self.estimators[dom] is not None and self.observed_steps[dom] % self.refit_every == 0)
            )
            if should_fit:
                flat_rows = [r for grp in self.buffers[dom] for r in grp]
                if len({r["target"] for r in flat_rows}) >= 2:
                    est, fit_info = fit_estimator(rows=flat_rows, feature_config=self.feature_config, fit_config=self.fit_config)
                    self.estimators[dom] = est
                    self.retrain_counts[dom] += 1
                    self.last_fit_info[dom] = fit_info or {}

        zero_adv = sum(1 for r, b in zip(rewards, baselines) if abs(r - b) < 1e-8)
        return baselines, {
            "poise/used_estimator_frac": used_est_count / max(1, n),
            "poise/zero_adv_frac": zero_adv / max(1, n),
            "poise/ready_math": float(self.estimators["math"] is not None),
            "poise/ready_code": float(self.estimators["code"] is not None),
            "poise/ready_other": float(self.estimators["other"] is not None),
            "poise/buf_math": float(self.row_counts["math"]),
            "poise/buf_code": float(self.row_counts["code"]),
            "poise/buf_other": float(self.row_counts["other"]),
            "poise/retrains_total": float(sum(self.retrain_counts.values())),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "buffers": self.buffers,
            "row_counts": self.row_counts,
            "estimators": self.estimators,
            "observed_steps": self.observed_steps,
            "retrain_counts": self.retrain_counts,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.buffers = state["buffers"]
        self.row_counts = state["row_counts"]
        self.estimators = state["estimators"]
        self.observed_steps = state["observed_steps"]
        self.retrain_counts = state["retrain_counts"]


def train_guru(args: argparse.Namespace) -> int:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from torch.nn.utils import clip_grad_norm_
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    from mlcppo import MultiLayerCritic

    critic = "poise_l19" if args.critic == "poise" else args.critic
    spec = get_model_spec(args.model)
    batch_size = args.batch_size
    mini_batch_size = args.mini_batch_size if args.mini_batch_size > 0 else batch_size
    valid_critics = {"mean_mcpo", "final_head", "l19_mlp", "l19_v0", "prompt_v0", "poise_l19", "batch_loo", "dr_grpo", "logit_sum_ridge"} | set(NEW_CRITIC_NAMES)
    assert critic in valid_critics
    is_new_critic = critic in NEW_CRITIC_NAMES
    is_ridge_critic = critic == "logit_sum_ridge"
    assert args.critic_reduction in {"seq_mean", "token_sum", "vosb_sum"}
    if critic == "poise_l19":
        assert batch_size % 2 == 0
    if critic == "dr_grpo":
        assert batch_size % 4 == 0
    assert batch_size % mini_batch_size == 0

    preempt = PreemptionMonitor()
    model_dir = str(spec.local_dir)
    assert (Path(model_dir) / "config.json").is_file(), f"Missing model snapshot {model_dir}; run prep_all.py --models {spec.key}"
    train_path = WORK_DIR / "runs/guru_4b/train_noscience.jsonl"
    out_dir = RUNS_DIR / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    latest_dir = out_dir / "latest"

    if (out_dir / "final" / "adapter_config.json").is_file() and (latest_dir / "train_state.pt").is_file():
        st_done = torch.load(latest_dir / "train_state.pt", map_location="cpu", weights_only=False)
        if int(st_done.get("token_count", 0)) >= args.token_budget:
            print(f"[guru-train {args.run_name}] Already completed ({st_done['token_count']:,} >= {args.token_budget:,}); skipping!", flush=True)
            return 0

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda", 0)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    rows = [json.loads(line) for line in train_path.open("r", encoding="utf-8") if line.strip()]
    assert len(rows) == 1448, f"Expected 1448 GURU train rows, got {len(rows)}"

    tokenizer = load_model_tokenizer(spec)
    tokenizer.padding_side = "left"
    stop_token_ids = resolve_stop_token_ids(spec, tokenizer)
    stop_token_set = set(stop_token_ids)
    think_end_ids = tokenizer.encode("</think>", add_special_tokens=False)
    think_end_id = think_end_ids[-1] if think_end_ids else None

    base_model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    resuming = (latest_dir / "train_state.pt").is_file() and (latest_dir / "adapter_config.json").is_file()
    if resuming:
        print(f"[guru-train {args.run_name}] Resuming from {latest_dir}", flush=True)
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
    assert num_layers == spec.num_layers, f"Expected {spec.num_layers} layers for {spec.key}, got {num_layers}"

    poise_layer_0idx = spec.poise_layer_0idx
    poise_hs_idx = spec.poise_hidden_state_idx
    with torch.no_grad():
        hook_out = {}
        h = model.base_model.model.model.layers[poise_layer_0idx].register_forward_hook(
            lambda _m, _inp, out: hook_out.__setitem__("mid", (out[0] if isinstance(out, tuple) else out).detach())
        )
        dummy = torch.tensor([[stop_token_ids[0], stop_token_ids[0]]], device=device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, cache_enabled=False):
            d_out = model(input_ids=dummy, output_hidden_states=True, use_cache=False)
        h.remove()
        mid_err = (d_out.hidden_states[poise_hs_idx].float() - hook_out["mid"].float()).abs().max().item()
        assert mid_err < 1e-4, f"Middle-layer mismatch for {spec.key}: {mid_err}"
        print(
            f"[unit-test {spec.key}] Verified hidden_states[{poise_hs_idx}] == model.layers[{poise_layer_0idx}] "
            f"(max_err={mid_err:.2e}, stop_ids={stop_token_ids})",
            flush=True,
        )
        del d_out, hook_out, dummy

    critic_net = None
    critic_layers: list[int] = []
    poise_bank = None
    ridge_probe = None
    policy_optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=0.0)
    critic_optimizer = None
    if is_ridge_critic:
        ridge_probe = LogitSumLinearRidge(
            num_layers=num_layers,
            hidden_size=hidden_size,
            lambdas=(1e-3, 1e-2, 1e-1),
            replay_steps=8,
            lbfgs_iters=30,
            device=device,
        )
    elif is_new_critic:
        critic_net, critic_optimizer = build_new_critic(
            critic,
            hidden_size=hidden_size,
            num_layers=num_layers,
            head_size=256,
            mlp_lr=args.critic_mlp_lr,
            depth_lr=args.critic_depth_lr,
            weight_decay=0.01,
            device=device,
        )
    elif critic == "mean_mcpo":
        critic_layers = list(range(1, num_layers + 1))
        critic_net = MultiLayerCritic(hidden_size, critic_layers, head_size=256, aggregation="mean").to(device=device, dtype=torch.float32)
        critic_optimizer = torch.optim.AdamW(critic_net.parameters(), lr=args.critic_learning_rate)
    elif critic == "final_head":
        critic_layers = [num_layers]
        critic_net = MultiLayerCritic(hidden_size, critic_layers, head_size=256, aggregation="mean").to(device=device, dtype=torch.float32)
        critic_optimizer = torch.optim.AdamW(critic_net.parameters(), lr=args.critic_learning_rate)
    elif critic in {"l19_mlp", "l19_v0"}:
        critic_layers = [poise_hs_idx]
        critic_net = MultiLayerCritic(hidden_size, critic_layers, head_size=256, aggregation="mean").to(device=device, dtype=torch.float32)
        critic_optimizer = torch.optim.AdamW(critic_net.parameters(), lr=args.critic_learning_rate)
    elif critic == "prompt_v0":
        critic_layers = list(range(1, num_layers + 1))
        critic_net = MultiLayerCritic(hidden_size, critic_layers, head_size=256, aggregation="mean").to(device=device, dtype=torch.float32)
        critic_optimizer = torch.optim.AdamW(critic_net.parameters(), lr=args.critic_learning_rate)
    elif critic == "poise_l19":
        critic_layers = [poise_hs_idx]
        poise_bank = OnlineOfficialPOISE(bootstrap_steps=args.poise_bootstrap_steps, refit_every=1, min_fit_rows=args.poise_min_fit_rows, seed=args.seed)

    # Exact Tanmay convention: reset RNG after critic init
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    step = 0
    token_count = 0
    last_saved_tokens = 0
    saved_milestone = (out_dir / "tok_5M" / "adapter_config.json").is_file()

    if resuming:
        st = torch.load(latest_dir / "train_state.pt", map_location="cpu", weights_only=False)
        step = int(st["step"])
        token_count = int(st["token_count"])
        last_saved_tokens = token_count
        policy_optimizer.load_state_dict(st["policy_optimizer"])
        if critic_net is not None and st.get("critic_state") is not None:
            critic_net.load_state_dict(st["critic_state"], strict=True)
            critic_optimizer.load_state_dict(st["critic_optimizer"])
            if is_new_critic:
                critic_net.bias_calibrated = bool(st.get("critic_bias_calibrated", True))
        if poise_bank is not None and st.get("poise_state") is not None:
            poise_bank.load_state_dict(st["poise_state"])
        if ridge_probe is not None and st.get("ridge_state") is not None:
            ridge_probe.load_state_dict(st["ridge_state"])
        random.setstate(st["python_rng"])
        torch.set_rng_state(st["torch_rng"])
        torch.cuda.set_rng_state_all(st["cuda_rng"])
        print(f"[guru-train {args.run_name}] Resumed at step={step}, tokens={token_count:,}", flush=True)
        del st

    vllm_kwargs: dict[str, Any] = dict(
        model=model_dir,
        dtype="bfloat16",
        enable_lora=True,
        max_lora_rank=32,
        max_loras=1,
        max_model_len=args.max_prompt_length + args.max_completion_length,
        max_num_seqs=int(args.vllm_max_num_seqs) if args.vllm_max_num_seqs > 0 else max(batch_size, 32),
        gpu_memory_utilization=float(args.vllm_gpu_mem_util),
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        seed=args.seed,
    )
    spec_cfg = build_vllm_speculative_config(spec, args.spec_method)
    if spec_cfg is not None:
        vllm_kwargs["speculative_config"] = dict(spec_cfg)

    gpu_device_name = torch.cuda.get_device_name(0)
    t_vllm = time.monotonic()
    llm = LLM(**vllm_kwargs)
    print(f"[guru-train {args.run_name}] Warm vLLM ({spec.key}, spec={spec_cfg}) initialized on {gpu_device_name} in {time.monotonic()-t_vllm:.1f}s", flush=True)

    atomic_write_json(
        out_dir / "run_config.json",
        {
            "run_name": args.run_name,
            "model_key": spec.key,
            "hf_variant_name": spec.hf_variant_name,
            "num_layers": num_layers,
            "poise_layer_0idx": poise_layer_0idx,
            "stop_token_ids": stop_token_ids,
            "critic": critic,
            "critic_layers": critic_layers,
            "critic_reduction": args.critic_reduction,
            "token_budget": args.token_budget,
            "batch_size": batch_size,
            "mini_batch_size": mini_batch_size,
            "ppo_epochs": args.ppo_epochs,
            "critic_epochs": args.critic_epochs,
            "learning_rate": args.learning_rate,
            "critic_learning_rate": args.critic_learning_rate,
            "critic_mlp_lr": args.critic_mlp_lr,
            "critic_depth_lr": args.critic_depth_lr,
            "vllm_gpu_mem_util": args.vllm_gpu_mem_util,
            "vllm_max_num_seqs": args.vllm_max_num_seqs,
            "clip_epsilon": args.clip_epsilon,
            "critic_aux_weight": args.critic_aux_weight,
            "max_prompt_length": args.max_prompt_length,
            "max_completion_length": args.max_completion_length,
            "seed": args.seed,
            "spec_method": args.spec_method,
            "spec_config": spec_cfg,
            "model": f"{spec.hf_repo}@{spec.revision[:12]}",
            "gpu_device_name": gpu_device_name,
        },
    )

    sync_root = Path(f"/tmp/lora_sync_{args.run_name}_{os.getpid()}")
    sync_root.mkdir(parents=True, exist_ok=True)
    t_train_start = time.monotonic()
    start_tokens = token_count
    metrics_history: list[dict[str, Any]] = []

    def _save_checkpoint(tag: str) -> None:
        dest = out_dir / tag
        tmp_dest = out_dir / f".{tag}.{os.getpid()}.tmp"
        if tmp_dest.exists():
            shutil.rmtree(tmp_dest)
        tmp_dest.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(tmp_dest)
        tokenizer.save_pretrained(tmp_dest)
        torch.save(
            {
                "step": step,
                "token_count": token_count,
                "policy_optimizer": policy_optimizer.state_dict(),
                "critic_state": critic_net.state_dict() if critic_net is not None else None,
                "critic_optimizer": critic_optimizer.state_dict() if critic_optimizer is not None else None,
                "critic_bias_calibrated": bool(getattr(critic_net, "bias_calibrated", False)) if is_new_critic else False,
                "poise_state": poise_bank.state_dict() if poise_bank is not None else None,
                "ridge_state": ridge_probe.state_dict() if ridge_probe is not None else None,
                "python_rng": random.getstate(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
            },
            tmp_dest / "train_state.pt",
        )
        if dest.exists():
            shutil.rmtree(dest)
        os.replace(tmp_dest, dest)
        print(f"[ckpt {args.run_name}] Saved {dest} (step={step}, tokens={token_count:,})", flush=True)

    preempted = False
    try:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, cache_enabled=False):
            while token_count < args.token_budget and (args.max_steps <= 0 or step < args.max_steps):
                step += 1
                t_step = time.monotonic()

                if critic == "poise_l19":
                    prompts = random.sample(rows, k=batch_size // 2)
                    batch_rows = [r for r in prompts for _ in range(2)]
                elif critic == "dr_grpo":
                    prompts = random.sample(rows, k=batch_size // 4)
                    batch_rows = [r for r in prompts for _ in range(4)]
                else:
                    batch_rows = random.sample(rows, k=batch_size)

                prompt_ids_list = [
                    tokenizer(
                        render_thinking_prompt(tokenizer, [{"role": "user", "content": r["prompt"]}]),
                        add_special_tokens=False,
                    )["input_ids"][: args.max_prompt_length]
                    for r in batch_rows
                ]

                t_sync = time.monotonic()
                step_lora_dir = sync_root / f"step_{step}"
                if step_lora_dir.exists():
                    shutil.rmtree(step_lora_dir)
                model.save_pretrained(step_lora_dir)
                prev_lora_dir = sync_root / f"step_{step - 2}"
                if prev_lora_dir.exists():
                    shutil.rmtree(prev_lora_dir, ignore_errors=True)
                sync_s = time.monotonic() - t_sync

                t_gen = time.monotonic()
                sampling_params = [
                    SamplingParams(
                        temperature=1.0,
                        top_p=1.0,
                        top_k=-1,
                        max_tokens=args.max_completion_length,
                        logprobs=1,
                        seed=args.seed + step * 1000 + i,
                        detokenize=False,
                        ignore_eos=True,
                        stop_token_ids=stop_token_ids,
                        include_stop_str_in_output=True,
                    )
                    for i in range(len(batch_rows))
                ]
                vllm_outputs = llm.generate(
                    [{"prompt_token_ids": p} for p in prompt_ids_list],
                    sampling_params,
                    lora_request=LoRARequest(f"step_{step}", step, str(step_lora_dir)),
                    use_tqdm=False,
                )
                gen_s = time.monotonic() - t_gen

                gen_records = []
                for p_ids, out in zip(prompt_ids_list, vllm_outputs):
                    o = out.outputs[0]
                    tok_ids = list(o.token_ids)
                    assert list(out.prompt_token_ids) == p_ids and len(tok_ids) == len(o.logprobs) and len(tok_ids) > 0
                    if o.finish_reason == "stop" and tok_ids[-1] not in stop_token_set:
                        raise RuntimeError(f"Missing terminal EOS on stop (last={tok_ids[-1]}, stop_ids={stop_token_ids})")
                    if any(t in stop_token_set for t in tok_ids[:-1]):
                        raise RuntimeError("Tokens generated after EOS")
                    gen_records.append({
                        "tokens": tok_ids,
                        "log_probs": [float(d[t].logprob) for t, d in zip(tok_ids, o.logprobs)],
                        "finish_reason": o.finish_reason,
                        "is_loop": detect_repetition_loop(tok_ids, finish_reason=o.finish_reason),
                        "text": tokenizer.decode(tok_ids, skip_special_tokens=True),
                    })

                t_ver = time.monotonic()
                verify_payloads = [
                    {
                        "data_source": row["data_source"],
                        "completion": rec["text"],
                        "ground_truth": row["ground_truth"],
                        "extra_info": row.get("extra_info") or {},
                    }
                    for row, rec in zip(batch_rows, gen_records)
                ]
                ver_results = score_guru_items(verify_payloads, max_workers=args.verify_workers, timeout_s=45)
                rewards_list = [float(r["reward"]) for r in ver_results]
                verify_errors = [str(r["error"]) for r in ver_results if r["error"] is not None]
                verify_err_rate = len(verify_errors) / max(1, len(verify_payloads))
                if verify_err_rate > 0.5:
                    raise RuntimeError(f"Verifier error rate {verify_err_rate:.0%} at step {step}; sample: {verify_errors[0]}")
                verify_s = time.monotonic() - t_ver

                t_fwd = time.monotonic()
                model.eval()
                if critic_net is not None:
                    critic_net.eval()

                need_hidden = critic in {"mean_mcpo", "final_head", "l19_mlp", "l19_v0", "prompt_v0", "poise_l19"}
                need_entropy = critic == "poise_l19"
                need_vosb = args.critic_reduction == "vosb_sum"

                rollouts = []
                all_ratio_devs = []
                all_abs_dlps = []
                poise_p_vecs, poise_r_vecs, poise_scalars = [], [], []

                from contextlib import nullcontext
                if is_ridge_critic:
                    tap_ctx = StreamingRidgeTap(model, ridge_probe, subsample_k=32)
                elif is_new_critic:
                    tap_ctx = StreamingLayerTap(model, mode=critic_tap_mode(critic))
                else:
                    tap_ctx = nullcontext()
                ridge_sub_list: list[Any] = []
                ridge_base_list: list[Any] = []
                with torch.no_grad(), tap_ctx as tap:
                    for idx in range(len(batch_rows)):
                        p_ids = prompt_ids_list[idx]
                        rec = gen_records[idx]
                        t_ids = rec["tokens"]
                        width = len(p_ids)
                        length = len(t_ids)

                        inp = torch.tensor([p_ids + t_ids], dtype=torch.long, device=device)
                        attn = torch.ones_like(inp, dtype=torch.long)
                        comp = torch.tensor([t_ids], dtype=torch.long, device=device)
                        mask = torch.ones((1, length), dtype=torch.bool, device=device)
                        beh_lp = torch.tensor([rec["log_probs"]], dtype=torch.float32, device=device)

                        if tap is not None:
                            tap.prepare(width - 1, length)
                        out = model(
                            input_ids=inp,
                            attention_mask=attn,
                            position_ids=position_ids_from_mask(attn),
                            output_hidden_states=need_hidden,
                            use_cache=False,
                        )
                        logits = out.logits[:, width - 1 : width - 1 + length]
                        old_lp, ent, vosb_w = sequence_log_probs_and_stats(
                            logits, comp, temperature=1.0, need_entropy=need_entropy, need_vosb=need_vosb
                        )

                        dlp = (old_lp - beh_lp).float()
                        all_abs_dlps.append(dlp.abs().squeeze(0).cpu())
                        all_ratio_devs.append(dlp.exp().sub(1.0).abs().squeeze(0).cpu())

                        features_cpu: Any = []
                        baseline = torch.zeros((1, length), dtype=torch.float32, device=device)
                        head_disagreement = 0.0
                        z_final_cpu = None
                        z_depth_cpu = None

                        if is_ridge_critic and tap is not None:
                            r_base, r_sub = tap.pop_result()
                            ridge_base_list.append(r_base)
                            ridge_sub_list.append(r_sub)
                        elif tap is not None:
                            features_cpu = tap.pop_features()
                            if not (step == 1 and not critic_net.bias_calibrated):
                                c_out = forward_new_critic(critic, critic_net, features_cpu, device)
                                baseline = c_out.baseline.detach()
                                z_final_cpu = c_out.final_logit.detach().cpu()
                                z_depth_cpu = c_out.depth_logit.detach().cpu()
                        elif critic in {"mean_mcpo", "final_head", "l19_mlp"}:
                            feats = [out.hidden_states[ly][:, width - 1 : width - 1 + length].detach() for ly in critic_layers]
                            baseline, head_vals, _ = critic_net(feats)
                            head_disagreement = float(head_vals.float().std(dim=-1, unbiased=False).mean().item())
                            features_cpu = [f.cpu() for f in feats]
                        elif critic in {"prompt_v0", "l19_v0"}:
                            feats_0 = [out.hidden_states[ly][:, width - 1 : width].detach() for ly in critic_layers]
                            b0, hv0, _ = critic_net(feats_0)
                            baseline = b0.expand(1, length).contiguous()
                            head_disagreement = float(hv0.float().std(dim=-1, unbiased=False).mean().item())
                            features_cpu = [f.cpu() for f in feats_0]
                        elif critic == "poise_l19":
                            h_mid = out.hidden_states[poise_hs_idx][0].detach()
                            poise_p_vecs.append(pool_last_n(h_mid[:width], n=10))
                            poise_r_vecs.append(pool_last_n(h_mid[width : width + length], n=10))
                            om, rm, am = split_reasoning_answer_entropy(ent[0], t_ids, think_end_id)
                            poise_scalars.append({
                                "output_mean_token_entropy": om,
                                "reasoning_mean_token_entropy": rm,
                                "answer_mean_token_entropy": am,
                            })

                        del out, logits
                        rollouts.append({
                            "input_ids": inp,
                            "attention_mask": attn,
                            "completions": comp,
                            "mask": mask,
                            "prompt_width": width,
                            "old_log_probs": old_lp.detach(),
                            "behavior_log_probs": beh_lp.detach(),
                            "vosb_weights": vosb_w.detach().cpu() if vosb_w is not None else None,
                            "baseline": baseline.detach(),
                            "z_final": z_final_cpu,
                            "z_depth": z_depth_cpu,
                            "critic_features": features_cpu,
                            "reward": rewards_list[idx],
                            "disagreement": head_disagreement,
                            "finish_reason": rec["finish_reason"],
                            "is_loop": rec["is_loop"],
                            "length": length,
                        })

                fwd_s = time.monotonic() - t_fwd

                all_dev_t = torch.cat(all_ratio_devs)
                all_dlp_t = torch.cat(all_abs_dlps)
                q_dev = torch.quantile(all_dev_t, torch.tensor([0.5, 0.95, 0.99, 1.0])).tolist()
                sync_median_dev = float(q_dev[0])
                sync_p95_dev = float(q_dev[1])
                sync_frac_above_clip = float((all_dev_t > args.clip_epsilon).float().mean().item())
                sync_mean_dlp = float(all_dlp_t.mean().item())
                sync_max_dlp = float(all_dlp_t.max().item())
                if not math.isfinite(sync_median_dev) or sync_median_dev > args.max_sync_median_dev:
                    raise RuntimeError(f"vLLM-vs-PyTorch sync check FAILED at step {step}: median_ratio_dev={sync_median_dev:.4f}")

                extra_diag: dict[str, float] = {}
                if critic == "poise_l19":
                    poise_baselines, extra_diag = poise_bank.compute_baselines_and_update(
                        step=step,
                        rows_meta=batch_rows,
                        rewards=rewards_list,
                        prompt_vecs=poise_p_vecs,
                        response_vecs=poise_r_vecs,
                        scalar_dicts=poise_scalars,
                    )
                    for ro, bval in zip(rollouts, poise_baselines):
                        ro["baseline"] = torch.full((1, ro["length"]), float(bval), dtype=torch.float32, device=device)
                elif critic == "batch_loo":
                    loo_b = compute_batch_loo_baselines(rewards_list)
                    for ro, bval in zip(rollouts, loo_b):
                        ro["baseline"] = torch.full((1, ro["length"]), float(bval), dtype=torch.float32, device=device)
                elif critic == "dr_grpo":
                    dr_b, dr_zero_grp = compute_dr_grpo_baselines(rewards_list, group_size=4)
                    extra_diag["dr_grpo/zero_group_frac"] = float(dr_zero_grp)
                    for ro, bval in zip(rollouts, dr_b):
                        ro["baseline"] = torch.full((1, ro["length"]), float(bval), dtype=torch.float32, device=device)
                elif is_ridge_critic:
                    if not ridge_probe.fitted or any(rb is None for rb in ridge_base_list):
                        loo_b = compute_batch_loo_baselines(rewards_list)
                        for ro, bval in zip(rollouts, loo_b):
                            ro["baseline"] = torch.full((1, ro["length"]), float(bval), dtype=torch.float32, device=device)
                    else:
                        for ro, r_base in zip(rollouts, ridge_base_list):
                            ro["baseline"] = r_base.to(device=device, dtype=torch.float32)
                    k_min = min(s.shape[1] for s in ridge_sub_list)
                    sub_stack = torch.stack([s[:, :k_min, :] for s in ridge_sub_list], dim=0)
                    extra_diag.update(ridge_probe.observe_and_fit(sub_stack, rewards_list, [ro["length"] for ro in rollouts]))
                    ridge_sub_list.clear()
                    ridge_base_list.clear()
                elif is_new_critic and step == 1 and not critic_net.bias_calibrated:
                    loo_b = compute_batch_loo_baselines(rewards_list)
                    for ro, bval in zip(rollouts, loo_b):
                        ro["baseline"] = torch.full((1, ro["length"]), float(bval), dtype=torch.float32, device=device)

                tis_gt2_count = 0
                tis_tok_count = 0
                for ro in rollouts:
                    r_t = torch.tensor([[ro["reward"]]], dtype=torch.float32, device=device)
                    ro["advantages"] = (r_t - ro["baseline"]).detach()
                    tis_raw = torch.exp(ro["old_log_probs"] - ro["behavior_log_probs"]).detach()
                    m_ro = ro["mask"]
                    tis_gt2_count += int((tis_raw[m_ro] > 2.0).sum().item())
                    tis_tok_count += int(m_ro.sum().item())
                    ro["tis_weights"] = tis_raw.clamp(max=args.tis_cap) if args.tis_cap > 0.0 else None

                sync_tis_frac_gt2 = tis_gt2_count / max(1, tis_tok_count)
                ev_early, ev_mid, ev_late = compute_segment_explained_variance(rollouts)
                extra_diag.update(compute_rich_critic_diagnostics(rollouts))
                for ro in rollouts:
                    ro.pop("z_final", None)
                    ro.pop("z_depth", None)

                t_upd = time.monotonic()
                critic_loss_sum = 0.0
                critic_mb_count = 0
                bf16_sat_count = 0
                bf16_total_count = 0
                if critic_net is not None:
                    if is_new_critic and not critic_net.bias_calibrated:
                        rew_mean_s1 = sum(rewards_list) / max(1, len(rewards_list))
                        b0_val = critic_net.init_bias_from_rate(rew_mean_s1)
                        print(f"[guru-train {args.run_name}] Step-1 batch_loo baseline + calibrated b0={b0_val:.3f} (rew={rew_mean_s1:.3f})", flush=True)
                    critic_net.train()
                    for _ in range(args.critic_epochs):
                        for mb_start in range(0, len(rollouts), mini_batch_size):
                            mb = rollouts[mb_start : mb_start + mini_batch_size]
                            critic_optimizer.zero_grad(set_to_none=True)
                            mb_loss_acc = 0.0
                            if is_new_critic:
                                divisor = float(len(mb) * args.max_completion_length)
                                for ro in mb:
                                    c_out = forward_new_critic(critic, critic_net, ro["critic_features"], device)
                                    bf16_sat_count += int(((c_out.baseline <= 1e-4) | (c_out.baseline >= 1.0 - 1e-4)).sum().item())
                                    bf16_total_count += int(c_out.baseline.numel())
                                    loss_v = token_weighted_bce_with_logits(c_out.total_logit, ro["reward"], divisor=divisor)
                                    loss_v.backward()
                                    mb_loss_acc += float(loss_v.item())
                            else:
                                for ro in mb:
                                    feats = [f.to(device) for f in ro["critic_features"]]
                                    b_pred, hv_pred, _ = critic_net(feats)
                                    bf16_sat_count += int(((hv_pred <= 1e-4) | (hv_pred >= 1.0 - 1e-4)).sum().item())
                                    bf16_total_count += int(hv_pred.numel())
                                    ret_t = torch.tensor([ro["reward"]], dtype=torch.float32, device=device)
                                    if critic in {"prompt_v0", "l19_v0"}:
                                        c_mask = torch.ones((1, 1), dtype=torch.bool, device=device)
                                        c_red = "seq_mean"
                                    else:
                                        c_mask = ro["mask"]
                                        c_red = args.critic_reduction
                                    c_w = 1.0 / len(mb)
                                    loss_v = critic_loss_variant(
                                        b_pred, hv_pred, ret_t, c_mask, args.critic_aux_weight, reduction=c_red
                                    )
                                    (c_w * loss_v).backward()
                                    mb_loss_acc += c_w * float(loss_v.item())
                            clip_grad_norm_(critic_net.parameters(), 1.0, error_if_nonfinite=True)
                            critic_optimizer.step()
                            critic_loss_sum += mb_loss_acc
                            critic_mb_count += 1
                critic_loss_val = critic_loss_sum / max(1, critic_mb_count)
                critic_bf16_sat_frac = bf16_sat_count / max(1, bf16_total_count)

                for ro in rollouts:
                    ro["critic_features"] = None

                model.train()
                actor_loss_sum = 0.0
                total_actions = sum(ro["length"] for ro in rollouts)
                clipped_tokens_total = 0
                init_ratio_max_err = 0.0
                pre_clip_gnorms: list[float] = []
                skip_actor = all(float(ro["advantages"].abs().max().item()) < 1e-8 for ro in rollouts)

                if not skip_actor:
                    for epoch in range(args.ppo_epochs):
                        actor_loss_epoch = 0.0
                        for mb_start in range(0, len(rollouts), mini_batch_size):
                            mb = rollouts[mb_start : mb_start + mini_batch_size]
                            policy_optimizer.zero_grad(set_to_none=True)
                            for ro in mb:
                                w = 1.0 / len(mb)
                                out = model(
                                    input_ids=ro["input_ids"],
                                    attention_mask=ro["attention_mask"],
                                    position_ids=position_ids_from_mask(ro["attention_mask"]),
                                    use_cache=False,
                                )
                                start = ro["prompt_width"] - 1
                                logits = out.logits[:, start : start + ro["length"]]
                                new_lp, _, _ = sequence_log_probs_and_stats(logits, ro["completions"], temperature=1.0)
                                ratio = torch.exp(new_lp - ro["old_log_probs"])
                                clipped_tokens_total += int(((ratio[ro["mask"]] - 1.0).abs() > args.clip_epsilon).sum().item())
                                if epoch == 0 and mb_start == 0:
                                    err = float((ratio[ro["mask"]] - 1.0).abs().max().item())
                                    init_ratio_max_err = max(init_ratio_max_err, err)
                                    if not torch.isfinite(ratio[ro["mask"]]).all() or err > args.ratio_tolerance:
                                        raise RuntimeError(f"Unchanged-policy ratio error too large: {err:.6g}")
                                ppo_l = actor_surrogate_loss(ratio, ro["advantages"], ro["mask"], args.clip_epsilon, tis_weights=ro["tis_weights"])
                                (w * ppo_l).backward()
                                actor_loss_epoch += (w / (len(rollouts) / mini_batch_size)) * float(ppo_l.item())
                            gnorm = float(clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True).item())
                            pre_clip_gnorms.append(gnorm)
                            policy_optimizer.step()
                        actor_loss_sum += actor_loss_epoch

                actor_loss_val = actor_loss_sum / max(1, args.ppo_epochs)
                actor_pre_clip_gnorm = sum(pre_clip_gnorms) / max(1, len(pre_clip_gnorms))
                actor_grad_clip_hit_frac = sum(1 for g in pre_clip_gnorms if g > 1.0) / max(1, len(pre_clip_gnorms))
                upd_s = time.monotonic() - t_upd
                step_s = time.monotonic() - t_step

                token_count += total_actions
                mean_reward = sum(rewards_list) / len(rewards_list)
                mean_baseline = sum(float(ro["baseline"].sum().item()) for ro in rollouts) / max(1, total_actions)
                mean_baseline_seq = sum(float(ro["baseline"].mean().item()) for ro in rollouts) / len(rollouts)
                mean_disagreement = sum(ro["disagreement"] * ro["length"] for ro in rollouts) / max(1, total_actions)
                trunc_rate = sum(1 for ro in rollouts if ro["finish_reason"] == "length") / len(rollouts)
                loop_rate = sum(1 for ro in rollouts if ro["is_loop"]) / len(rollouts)
                clip_frac = clipped_tokens_total / max(1, total_actions * args.ppo_epochs)
                elapsed_total = time.monotonic() - t_train_start
                session_tokens = token_count - start_tokens
                tok_per_s = session_tokens / max(elapsed_total, 1e-6)
                peak_gb = torch.cuda.max_memory_allocated() / (1024**3)

                row_metrics = {
                    "step": step,
                    "generated_tokens": token_count,
                    "batch_tokens": total_actions,
                    "train/reward": mean_reward,
                    "train/baseline_seq_mean": mean_baseline_seq,
                    "train/baseline_mean": mean_baseline,
                    "train/actor_loss": actor_loss_val,
                    "train/critic_loss": critic_loss_val,
                    "train/critic_disagreement": mean_disagreement,
                    "train/clip_fraction": clip_frac,
                    "train/truncation_rate": trunc_rate,
                    "train/loop_rate": loop_rate,
                    "train/mean_length": total_actions / len(rollouts),
                    "actor/pre_clip_grad_norm": actor_pre_clip_gnorm,
                    "actor/grad_clip_hit_frac": actor_grad_clip_hit_frac,
                    "critic/bf16_sat_frac": critic_bf16_sat_frac,
                    "critic/ev_early": ev_early,
                    "critic/ev_mid": ev_mid,
                    "critic/ev_late": ev_late,
                    "verify/error_rate": verify_err_rate,
                    "sync/init_ratio_max_err": init_ratio_max_err,
                    "sync/vllm_median_ratio_dev": sync_median_dev,
                    "sync/vllm_p95_ratio_dev": sync_p95_dev,
                    "sync/vllm_frac_above_clip": sync_frac_above_clip,
                    "sync/tis_frac_gt2": sync_tis_frac_gt2,
                    "sync/vllm_mean_abs_dlp": sync_mean_dlp,
                    "sync/vllm_max_abs_dlp": sync_max_dlp,
                    "perf/step_s": step_s,
                    "perf/sync_s": sync_s,
                    "perf/gen_s": gen_s,
                    "perf/verify_s": verify_s,
                    "perf/fwd_s": fwd_s,
                    "perf/upd_s": upd_s,
                    "perf/tok_per_s": tok_per_s,
                    "perf/peak_gpu_gb": peak_gb,
                    **extra_diag,
                }
                with (out_dir / "metrics.jsonl").open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(row_metrics) + "\n")
                metrics_history.append(row_metrics)

                print(
                    f"[{args.run_name} s{step:03d} | {token_count/1e6:5.2f}M/{args.token_budget/1e6:.1f}M] "
                    f"rew={mean_reward:.3f} c_loss={critic_loss_val:.4f} base={mean_baseline_seq:.3f} "
                    f"trunc={trunc_rate*100:.1f}% len={total_actions/len(rollouts):.0f} "
                    f"sync_med={sync_median_dev:.4f} err={verify_err_rate:.2f} "
                    f"t={step_s:.1f}s (gen={gen_s:.1f} ver={verify_s:.1f} fwd={fwd_s:.1f} upd={upd_s:.1f}) "
                    f"tok/s={tok_per_s:.0f} peak={peak_gb:.1f}GB",
                    flush=True,
                )

                if args.milestone_tokens > 0 and not saved_milestone and token_count >= args.milestone_tokens:
                    _save_checkpoint("tok_5M")
                    saved_milestone = True
                if (
                    token_count - last_saved_tokens >= args.save_every_tokens
                    or token_count >= args.token_budget
                    or (args.max_steps > 0 and step >= args.max_steps)
                ):
                    _save_checkpoint("latest")
                    last_saved_tokens = token_count

                rollouts = None
                policy_optimizer.zero_grad(set_to_none=True)
                if critic_optimizer is not None:
                    critic_optimizer.zero_grad(set_to_none=True)

                if preempt.requested and token_count < args.token_budget:
                    _save_checkpoint("latest")
                    preempted = True
                    break

        if not preempted:
            _save_checkpoint("final")
            atomic_write_json(
                out_dir / "train_summary.json",
                {
                    "run_name": args.run_name,
                    "critic": critic,
                    "steps": step,
                    "generated_tokens": token_count,
                    "elapsed_s": round(time.monotonic() - t_train_start, 1),
                    "final_adapter_rel_path": f"runs/{args.run_name}/final",
                },
            )
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
        shutil.rmtree(sync_root, ignore_errors=True)

    return 75 if preempted else 0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--model", default="qwen3_4b", choices=sorted(MODEL_SPECS.keys()))
    p.add_argument(
        "--critic",
        required=True,
        choices=["mean_mcpo", "final_head", "l19_mlp", "l19_v0", "prompt_v0", "poise_l19", "poise", "batch_loo", "dr_grpo", "logit_sum_ridge"] + sorted(NEW_CRITIC_NAMES),
    )
    p.add_argument("--token-budget", type=int, default=10_000_000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--mini-batch-size", type=int, default=8)
    p.add_argument("--ppo-epochs", type=int, default=2)
    p.add_argument("--critic-epochs", type=int, default=1)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--critic-learning-rate", type=float, default=1e-4)
    p.add_argument("--critic-mlp-lr", type=float, default=3e-4)
    p.add_argument("--critic-depth-lr", type=float, default=3e-5)
    p.add_argument("--vllm-gpu-mem-util", type=float, default=0.45)
    p.add_argument("--vllm-max-num-seqs", type=int, default=0)
    p.add_argument("--clip-epsilon", type=float, default=0.2)
    p.add_argument("--critic-aux-weight", type=float, default=0.25)
    p.add_argument("--critic-reduction", default="seq_mean")
    p.add_argument("--tis-cap", type=float, default=0.0)
    p.add_argument("--max-prompt-length", type=int, default=4096)
    p.add_argument("--max-completion-length", type=int, default=16384)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-every-tokens", type=int, default=500_000)
    p.add_argument("--milestone-tokens", type=int, default=5_000_000)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--poise-bootstrap-steps", type=int, default=16)
    p.add_argument("--poise-min-fit-rows", type=int, default=16)
    p.add_argument("--spec-method", default="auto", choices=["auto", "eagle3", "ngram", "none"])
    p.add_argument("--ratio-tolerance", type=float, default=0.01)
    p.add_argument("--max-sync-median-dev", type=float, default=0.05)
    p.add_argument("--verify-workers", type=int, default=12)
    args = p.parse_args()
    sys.exit(train_guru(args))


if __name__ == "__main__":
    main()
