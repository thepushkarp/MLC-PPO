"""Stage 0 — 15-minute offline prequential critic tournament (zero full RL training).

Generates `num_steps` rollout batches (`batch_size=32`, default `16` or `32` steps) once
with vLLM on the base model, verifies them, streams pre-action hidden states through
`StreamingLayerTap(mode="offline_all")`, and evaluates all candidate critic heads
prequentially on the EXACT same trajectories (scoring batch `k` using parameters trained
only on batches `1 .. k-1`):

  1. `final_rms`              — matched final-layer RMSNorm MLP + token BCE + b0 init
  2. `residual_mcpo_1e-4`     — 1-band residual MCPO (mlp_lr=1e-4, depth_lr=1e-5)
  3. `residual_mcpo_3e-4`     — 1-band residual MCPO (mlp_lr=3e-4, depth_lr=3e-5)  [default]
  4. `residual_mcpo_1e-3`     — 1-band residual MCPO (mlp_lr=1e-3, depth_lr=1e-4)
  5. `residual_mcpo_3band`    — 3-band (early/mid/late) residual MCPO (3e-4 / 3e-5)
  6. `logit_sum_ridge`        — Opus #1 convex all-layer linear probe via L-BFGS Ridge
  7. `mean_mcpo_legacy`       — Original 36-MLP prob-avg + seq_mean BCE + 0.25 aux (when enabled)

Reports pre-fit token-weighted EV (early/mid/late & uncentered), Brier, bias, and
`delta_brier_depth` across steps 2..N, plus early-phase (steps 2..16) breakdown.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modal_exp.slurm.critic_heads import (
    LogitSumLinearRidge,
    ResidualMCPO,
    StreamingLayerTap,
    compute_rich_critic_diagnostics,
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
from modal_exp.slurm.paths import DAPO_DATA_DIR, EVALS_DIR, atomic_write_json
from modal_exp.slurm.train_dapo_local import (
    compute_batch_loo_baselines,
    compute_segment_ev,
    format_thinking_math_messages,
    position_ids_from_mask,
)
from modal_exp.slurm.verifiers import score_dapo_math_items


def _summarize_step(name: str, rollouts_view: list[dict[str, Any]]) -> dict[str, float]:
    ev_e, ev_m, ev_l = compute_segment_ev(rollouts_view)
    rich = compute_rich_critic_diagnostics(rollouts_view)
    return {
        "ev_early": ev_e,
        "ev_mid": ev_m,
        "ev_late": ev_l,
        "bias_tok": rich.get("critic/bias_tok", 0.0),
        "brier_tok": rich.get("critic/brier_tok", 0.0),
        "ev_uncentered": rich.get("critic/ev_uncentered", 0.0),
        "delta_brier_depth": rich.get("critic/delta_brier_depth", 0.0),
        "z_final_std": rich.get("critic/z_final_std", 0.0),
        "z_depth_std": rich.get("critic/z_depth_std", 0.0),
    }


def run_benchmark(args: argparse.Namespace) -> int:
    import torch
    from torch.nn.utils import clip_grad_norm_
    from transformers import AutoModelForCausalLM
    from vllm import LLM, SamplingParams

    spec = get_model_spec(args.model)
    model_dir = str(spec.local_dir)
    train_path = DAPO_DATA_DIR / "train.jsonl"
    assert (Path(model_dir) / "config.json").is_file(), f"Missing model snapshot {model_dir}; run prep_all.py --models {spec.key}"
    assert train_path.is_file(), f"Missing {train_path}"

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda", 0)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    rows = [json.loads(l) for l in train_path.open("r", encoding="utf-8") if l.strip()]
    order = list(range(len(rows)))
    rng = random.Random(args.seed)
    rng.shuffle(order)

    tokenizer = load_model_tokenizer(spec)
    stop_token_ids = resolve_stop_token_ids(spec, tokenizer)

    # Step 1: Generate all `num_steps * batch_size` rollouts once with vLLM, then shut down vLLM cleanly
    total_prompts = args.num_steps * args.batch_size
    chosen_rows = [rows[order[i % len(order)]] for i in range(total_prompts)]
    prompt_ids_all: list[list[int]] = []
    for r in chosen_rows:
        p_txt = render_thinking_prompt(tokenizer, format_thinking_math_messages(r["problem"]))
        prompt_ids_all.append(tokenizer.encode(p_txt, add_special_tokens=False)[: args.max_prompt_length])

    t0 = time.monotonic()
    vllm_kwargs: dict[str, Any] = {
        "model": model_dir,
        "dtype": "bfloat16",
        "max_model_len": args.max_prompt_length + args.max_completion_length,
        "gpu_memory_utilization": float(args.vllm_gpu_mem_util),
        "max_num_seqs": int(args.vllm_max_num_seqs),
        "enable_prefix_caching": True,
        "disable_log_stats": True,
    }
    spec_cfg = build_vllm_speculative_config(spec, args.spec_method)
    if spec_cfg is not None:
        vllm_kwargs["speculative_config"] = dict(spec_cfg)

    print(f"[stage0 {spec.key}] Generating {total_prompts} rollouts ({args.num_steps} steps x {args.batch_size}) via vLLM...", flush=True)
    llm = LLM(**vllm_kwargs)
    sp = SamplingParams(
        n=1,
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=args.max_completion_length,
        seed=args.seed * 10000 + 1,
        detokenize=False,
        ignore_eos=True,
        stop_token_ids=stop_token_ids,
        include_stop_str_in_output=True,
    )
    vllm_outs = llm.generate([{"prompt_token_ids": p} for p in prompt_ids_all], sampling_params=sp, use_tqdm=False)
    try:
        llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass
    del llm
    gc.collect()
    torch.cuda.empty_cache()

    items: list[dict[str, Any]] = []
    verify_payloads: list[dict[str, Any]] = []
    for idx, (row, p_ids, req_out) in enumerate(zip(chosen_rows, prompt_ids_all, vllm_outs)):
        o = req_out.outputs[0]
        c_ids = list(o.token_ids) or [stop_token_ids[0]]
        comp_txt = tokenizer.decode(c_ids, skip_special_tokens=True)
        items.append({"prompt_ids": p_ids, "comp_ids": c_ids, "length": len(c_ids)})
        verify_payloads.append({"index": idx, "sample_idx": 0, "completion": comp_txt, "gold": row["gold"]})

    v_outs = score_dapo_math_items(verify_payloads, strip_think=True, max_workers=args.verify_workers)
    rmap = {res["index"]: float(res["score"]) for res in v_outs}
    for i, it in enumerate(items):
        it["reward"] = rmap[i]
    mean_acc = sum(it["reward"] for it in items) / len(items)
    mean_len = sum(it["length"] for it in items) / len(items)
    print(f"[stage0 {spec.key}] Generated & verified {len(items)} rollouts in {time.monotonic()-t0:.1f}s (acc={mean_acc*100:.1f}%, mean_len={mean_len:.0f})", flush=True)

    # Step 2: Load HF backbone once and stream step-by-step through all candidate critics
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()
    cfg = getattr(model.config, "text_config", model.config)
    hidden_size = int(cfg.hidden_size)
    num_layers = int(cfg.num_hidden_layers)

    # Build neural competitors
    neural_specs = [
        ("final_rms_3e-4", 0, 3e-4, 0.0),
        ("res1_1e-4", 1, 1e-4, 1e-5),
        ("res1_3e-4", 1, 3e-4, 3e-5),
        ("res1_1e-3", 1, 1e-3, 1e-4),
        ("res3_3e-4", 3, 3e-4, 3e-5),
        ("res3_1e-3", 3, 1e-3, 1e-4),
    ]
    critics: dict[str, tuple[ResidualMCPO, torch.optim.Optimizer, int]] = {}
    for name, nb, mlr, dlr in neural_specs:
        torch.manual_seed(args.seed)
        net = ResidualMCPO(hidden_size, num_bands=nb, head_size=256).to(device=device, dtype=torch.float32)
        opt = net.make_optimizer(mlp_lr=mlr, depth_lr=dlr, weight_decay=0.01)
        critics[name] = (net, opt, nb)

    ridge = LogitSumLinearRidge(
        num_layers=num_layers,
        hidden_size=hidden_size,
        lambdas=(1e-3, 1e-2, 1e-1),
        replay_steps=8,
        lbfgs_iters=30,
        device=device,
    )

    history: dict[str, list[dict[str, float]]] = {name: [] for name, *_ in neural_specs}
    history["logit_sum_ridge"] = []

    with StreamingLayerTap(model, mode="offline_all", subsample_k=args.subsample_k) as tap:
        for step in range(1, args.num_steps + 1):
            t_s = time.monotonic()
            batch_items = items[(step - 1) * args.batch_size : step * args.batch_size]
            batch_feats: list[dict[str, Any]] = []
            with torch.no_grad():
                for it in batch_items:
                    p_ids, c_ids = it["prompt_ids"], it["comp_ids"]
                    full_ids = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
                    attn_mask = torch.ones_like(full_ids)
                    pos_ids = position_ids_from_mask(attn_mask)
                    tap.prepare(len(p_ids) - 1, len(c_ids))
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, cache_enabled=False):
                        _ = model(input_ids=full_ids, attention_mask=attn_mask, position_ids=pos_ids, output_hidden_states=False, use_cache=False)
                    batch_feats.append(tap.pop_features())

            rewards = [it["reward"] for it in batch_items]
            lengths = [it["length"] for it in batch_items]
            rew_mean = sum(rewards) / len(rewards)

            # A. Score & update all neural critics prequentially
            for name, (net, opt, nb) in critics.items():
                # 1) Pre-fit prediction on unseen batch
                if step == 1:
                    loo = compute_batch_loo_baselines(rewards)
                    views = [{"reward": r, "baseline": torch.full((1, l), bv)} for r, l, bv in zip(rewards, lengths, loo)]
                else:
                    net.eval()
                    views = []
                    with torch.no_grad():
                        for it, fdict in zip(batch_items, batch_feats):
                            xf = fdict["final"].to(device=device, dtype=torch.float32)
                            xb = [b.to(device=device, dtype=torch.float32) for b in (fdict["bands_1"] if nb == 1 else (fdict["bands_3"] if nb == 3 else []))]
                            cout = net(xf, xb)
                            views.append({
                                "reward": it["reward"],
                                "baseline": cout.baseline.cpu(),
                                "z_final": cout.final_logit.cpu(),
                                "z_depth": cout.depth_logit.cpu(),
                            })
                    history[name].append(_summarize_step(name, views))

                # 2) Step-1 bias init + online 1-epoch update
                if step == 1:
                    net.init_bias_from_rate(rew_mean)
                net.train()
                for mb_start in range(0, len(batch_items), args.mini_batch_size):
                    mb_it = batch_items[mb_start : mb_start + args.mini_batch_size]
                    mb_fd = batch_feats[mb_start : mb_start + args.mini_batch_size]
                    opt.zero_grad(set_to_none=True)
                    divisor = float(len(mb_it) * args.max_completion_length)
                    for it, fdict in zip(mb_it, mb_fd):
                        xf = fdict["final"].to(device=device, dtype=torch.float32)
                        xb = [b.to(device=device, dtype=torch.float32) for b in (fdict["bands_1"] if nb == 1 else (fdict["bands_3"] if nb == 3 else []))]
                        cout = net(xf, xb)
                        lv = token_weighted_bce_with_logits(cout.total_logit, it["reward"], divisor=divisor)
                        lv.backward()
                    clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                    opt.step()

            # B. Score & update convex L-BFGS Ridge on K-subsampled all-layer features
            # Pad/align K if any trajectory was shorter than subsample_k
            k_min = min(f["sub_layers"].shape[1] for f in batch_feats)
            sub_stack = torch.stack([f["sub_layers"][:, :k_min, :] for f in batch_feats], dim=0)  # [B, L, K, d]
            if step >= 2:
                r_preds = ridge.predict_selected(sub_stack)  # [B, K]
                r_views = [{"reward": r, "baseline": r_preds[i : i + 1]} for i, r in enumerate(rewards)]
                history["logit_sum_ridge"].append(_summarize_step("logit_sum_ridge", r_views))
            ridge.observe_and_fit(sub_stack, rewards, lengths)

            del batch_feats
            if step in {2, 4, 8, 16, args.num_steps}:
                print(f"[stage0 s{step:02d}/{args.num_steps}] ({time.monotonic()-t_s:.1f}s) pre-fit EV_late / Brier / Bias:", flush=True)
                for k_name, hist in history.items():
                    if hist:
                        h = hist[-1]
                        print(
                            f"  {k_name:<18} EV_late={h['ev_late']:+.3f}  EV_unc={h['ev_uncentered']:+.3f}  "
                            f"Brier={h['brier_tok']:.4f}  Bias={h['bias_tok']:+.4f}  dBrier_d={h['delta_brier_depth']:+.5f}",
                            flush=True,
                        )

    # Final aggregate table across steps 2..N (and early steps 2..min(16,N))
    summary: dict[str, Any] = {
        "model": spec.key,
        "num_steps": args.num_steps,
        "batch_size": args.batch_size,
        "mini_batch_size": args.mini_batch_size,
        "base_acc": mean_acc,
        "base_mean_len": mean_len,
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "methods": {},
    }

    print("\n================ STAGE 0 OFFLINE TOURNAMENT SUMMARY (PRE-FIT STEPS 2..N) ================", flush=True)
    print(f"{'Method':<18} | {'EV_e':>6} {'EV_m':>6} {'EV_l':>6} | {'EV_unc':>7} | {'Brier':>7} | {'|Bias|':>7} | {'dBrier_d':>9}", flush=True)
    print("-" * 88, flush=True)
    for m_name, hist in history.items():
        if not hist:
            continue
        agg = {
            k: sum(h[k] for h in hist) / len(hist)
            for k in ("ev_early", "ev_mid", "ev_late", "ev_uncentered", "brier_tok", "delta_brier_depth", "z_final_std", "z_depth_std")
        }
        agg["abs_bias_tok"] = sum(abs(h["bias_tok"]) for h in hist) / len(hist)
        agg["mean_bias_tok"] = sum(h["bias_tok"] for h in hist) / len(hist)
        summary["methods"][m_name] = agg
        print(
            f"{m_name:<18} | {agg['ev_early']:+6.3f} {agg['ev_mid']:+6.3f} {agg['ev_late']:+6.3f} | "
            f"{agg['ev_uncentered']:+7.3f} | {agg['brier_tok']:7.4f} | {agg['abs_bias_tok']:7.4f} | {agg['delta_brier_depth']:+9.5f}",
            flush=True,
        )

    out_path = EVALS_DIR / "stage0_offline" / f"{spec.key}_dapo_s{args.seed}.json"
    atomic_write_json(out_path, summary)
    print(f"\n[stage0] Saved full summary -> {out_path} (peak GPU={summary['peak_gpu_gb']:.2f} GB)", flush=True)
    return 0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="smollm3_3b", choices=sorted(MODEL_SPECS.keys()))
    p.add_argument("--num-steps", type=int, default=24)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--mini-batch-size", type=int, default=8)
    p.add_argument("--subsample-k", type=int, default=32)
    p.add_argument("--max-prompt-length", type=int, default=4096)
    p.add_argument("--max-completion-length", type=int, default=16384)
    p.add_argument("--vllm-gpu-mem-util", type=float, default=0.85)
    p.add_argument("--vllm-max-num-seqs", type=int, default=64)
    p.add_argument("--spec-method", default="auto", choices=["auto", "eagle3", "ngram", "none"])
    p.add_argument("--verify-workers", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    sys.exit(run_benchmark(args))


if __name__ == "__main__":
    main()
