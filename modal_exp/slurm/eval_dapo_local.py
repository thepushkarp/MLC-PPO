"""Slurm-native fast merged-LoRA B200 evaluator for DAPO-Math-17K (16k thinking ON, unbiased pass@k)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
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
from modal_exp.slurm.models import (
    MODEL_SPECS,
    get_model_spec,
    load_model_tokenizer,
    render_thinking_prompt,
    resolve_stop_token_ids,
)
from modal_exp.slurm.paths import (
    DAPO_DATA_DIR,
    DATA_ROOT,
    EVALS_DIR,
    U16K_DATA_DIR,
    atomic_write_json,
    resolve_adapter_dir,
)
from modal_exp.slurm.verifiers import score_dapo_math_items

SUITE_PLANS: dict[str, list[tuple[str, int, float, float, int]]] = {
    "greedy4": [
        ("dapo_val", 1, 0.0, 1.0, -1),
        ("math500", 1, 0.0, 1.0, -1),
        ("aime24", 1, 0.0, 1.0, -1),
        ("aime25", 1, 0.0, 1.0, -1),
    ],
    "dapo_val_s4": [
        ("dapo_val", 4, 0.6, 0.95, 20),
    ],
    "mature_eval": [
        ("dapo_val", 4, 0.6, 0.95, 20),
        ("olympiad_math", 4, 0.6, 0.95, 20),
        ("aime24", 16, 0.6, 0.95, 20),
        ("aime25", 16, 0.6, 0.95, 20),
        ("aime26", 16, 0.6, 0.95, 20),
        ("gpqa_diamond", 4, 0.6, 0.95, 20),
    ],
}


def format_thinking_math_messages(problem: str) -> list[dict[str, str]]:
    return [
        {
            "role": "user",
            "content": problem.strip() + "\nPlease reason step by step, and put your final answer within \\boxed{}.",
        }
    ]


def pass_at_k_unbiased(n: int, c: int, k: int) -> float:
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


def assemble_suite_summary(out_dir: Path, label: str, suite: str, vllm_version: str = "0.17.1") -> dict[str, Any] | None:
    plan = SUITE_PLANS[suite]
    benchmarks: dict[str, Any] = {}
    for bname, *_ in plan:
        bf = out_dir / f"{bname}_summary.json"
        if not bf.is_file():
            return None
        benchmarks[bname] = json.loads(bf.read_text())
    results = {
        "label": label,
        "suite": suite,
        "thinking": True,
        "vllm_version": vllm_version,
        "benchmarks": benchmarks,
    }
    atomic_write_json(out_dir / "summary.json", results)
    return results


def eval_dapo(args: argparse.Namespace) -> None:
    import torch
    import vllm
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams

    out_dir = EVALS_DIR / "dapo_17k" / args.label / args.suite
    out_dir.mkdir(parents=True, exist_ok=True)

    full_plan = SUITE_PLANS[args.suite]
    if args.benchmarks:
        wanted = {b.strip() for b in args.benchmarks.split(",") if b.strip()}
        plan = [item for item in full_plan if item[0] in wanted]
        assert plan, f"No matching benchmarks for {wanted} in suite {args.suite}"
    else:
        plan = full_plan

    # Skip benchmarks already cached on disk
    pending_plan = [item for item in plan if not (out_dir / f"{item[0]}_summary.json").is_file()]
    if not pending_plan:
        print(f"[dapo-eval cache] {args.label}/{args.suite}: all requested benchmarks already cached!", flush=True)
        assembled = assemble_suite_summary(out_dir, args.label, args.suite, vllm.__version__)
        if assembled:
            print(f"[dapo-eval] Assembled {out_dir / 'summary.json'}", flush=True)
        return

    spec = get_model_spec(args.model)
    base_model_dir = spec.local_dir
    assert (base_model_dir / "config.json").is_file(), f"Missing model snapshot {base_model_dir}; run prep_all.py --models {spec.key}"
    tokenizer = load_model_tokenizer(spec)
    stop_ids = resolve_stop_token_ids(spec, tokenizer)

    merged_dir: Path | None = None
    serve_path = str(base_model_dir)
    if args.adapter_rel_path:
        adapter_dir = resolve_adapter_dir(args.adapter_rel_path)
        assert (adapter_dir / "adapter_config.json").is_file(), f"Missing adapter at {adapter_dir}"
        merged_dir = Path(f"/tmp/dapo_merged_{args.label}_{args.suite}_{os.getpid()}")
        if merged_dir.exists():
            shutil.rmtree(merged_dir)
        t_m = time.monotonic()
        bm = AutoModelForCausalLM.from_pretrained(str(base_model_dir), torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
        mm = PeftModel.from_pretrained(bm, str(adapter_dir)).merge_and_unload()
        if getattr(mm, "generation_config", None) is not None and not getattr(mm.generation_config, "do_sample", False):
            mm.generation_config.temperature = None
            mm.generation_config.top_p = None
            mm.generation_config.top_k = None
        mm.save_pretrained(str(merged_dir))
        tokenizer.save_pretrained(str(merged_dir))
        del mm, bm
        gc.collect()
        print(f"[dapo-eval {args.label}/{args.suite}] Merged LoRA in {time.monotonic()-t_m:.1f}s", flush=True)
        serve_path = str(merged_dir)

    t0 = time.monotonic()
    llm = None
    try:
        llm = LLM(
            model=serve_path,
            skip_tokenizer_init=True,
            dtype="bfloat16",
            max_model_len=20480,
            enable_prefix_caching=True,
            gpu_memory_utilization=0.90,
            max_num_seqs=spec.eval_max_num_seqs,
            disable_log_stats=True,
        )
        for bname, n_samples, temp, top_p, _plan_top_k in pending_plan:
            top_k = -1 if temp == 0.0 else spec.eval_top_k
            u16k_path = U16K_DATA_DIR / f"{bname}.jsonl"
            dapo_path = DAPO_DATA_DIR / f"{bname}.jsonl"
            src_path = u16k_path if (bname in {"olympiad_math", "gpqa_diamond"} and u16k_path.is_file()) else dapo_path
            assert src_path.is_file(), f"Missing benchmark file {src_path}"
            b_rows = [json.loads(l) for l in src_path.read_text().splitlines() if l.strip()]
            b_kind = "gpqa" if bname == "gpqa_diamond" else "math"

            p_ids_list = []
            for r in b_rows:
                msgs = r["messages"] if "messages" in r else format_thinking_math_messages(r["problem"])
                p_txt = render_thinking_prompt(tokenizer, msgs)
                p_ids_list.append(tokenizer.encode(p_txt, add_special_tokens=False)[:4096])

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
            outputs = llm.generate(
                [{"prompt_token_ids": p} for p in p_ids_list],
                sampling_params=SamplingParams(**sp_kwargs),
                use_tqdm=False,
            )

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

            scored = score_dapo_math_items(payloads, strip_think=True, max_workers=args.verify_workers)
            s_map = {(r["index"], r["sample_idx"]): (float(r["score"]), r["error"]) for r in scored}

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

            tmp_sf = out_dir / f".{bname}_scored.{os.getpid()}.tmp"
            with tmp_sf.open("w", encoding="utf-8") as sf:
                for pp in per_prob:
                    sf.write(json.dumps(pp) + "\n")
            os.replace(tmp_sf, out_dir / f"{bname}_scored.jsonl")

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
                "elapsed_s": round(gen_elapsed, 1),
            }
            atomic_write_json(out_dir / f"{bname}_summary.json", b_summ)
            pk_str = "/".join(f"@{k}={v:.1f}%" for k, v in ((int(kk.split("@")[1]), vv) for kk, vv in pk_dict.items()))
            print(
                f"[dapo-eval {args.label}/{args.suite}/{bname}] acc={b_summ['acc']:.2f}% (pass[{pk_str}], fin={b_summ['fin_acc']:.1f}%, "
                f"len={b_summ['mean_tokens']:.0f}, trunc={b_summ['trunc_rate']:.1f}%, loop={b_summ['loop_rate']:.1f}%, "
                f"err={errs}, {b_summ['tok_per_s']:.0f} tok/s)",
                flush=True,
            )
    finally:
        if llm is not None:
            try:
                llm.llm_engine.engine_core.shutdown()
            except Exception:
                pass
        if merged_dir is not None and merged_dir.exists():
            shutil.rmtree(merged_dir, ignore_errors=True)

    assembled = assemble_suite_summary(out_dir, args.label, args.suite, vllm.__version__)
    if assembled is not None:
        print(f"[dapo-eval DONE {args.label}/{args.suite}] Complete in {time.monotonic()-t0:.1f}s -> {out_dir / 'summary.json'}", flush=True)
    else:
        print(f"[dapo-eval PARTIAL {args.label}/{args.suite}] Completed subset in {time.monotonic()-t0:.1f}s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen3_4b", choices=sorted(MODEL_SPECS.keys()))
    p.add_argument("--label", required=True)
    p.add_argument("--adapter-rel-path", default="")
    p.add_argument("--suite", required=True, choices=list(SUITE_PLANS.keys()))
    p.add_argument("--benchmarks", default="", help="Optional comma-separated subset of benchmarks in suite")
    p.add_argument("--verify-workers", type=int, default=12)
    args = p.parse_args()
    eval_dapo(args)


if __name__ == "__main__":
    main()
