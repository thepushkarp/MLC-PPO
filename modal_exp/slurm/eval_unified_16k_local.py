"""Slurm-native Unified 16k 7-benchmark evaluator (exact Modal parity, zero Modal/W&B)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import statistics
import subprocess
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
    DATA_ROOT,
    EVALS_DIR,
    U16K_DATA_DIR,
    atomic_write_json,
    resolve_adapter_dir,
)
from modal_exp.slurm.verifiers import (
    extract_python_code,
    score_guru_items,
    score_lcb_u16k_items,
    score_u16k_gpqa_items,
    score_u16k_math_items,
)

UNIFIED_MAX_TOKENS = 16384
UNIFIED_TEMP = 0.6
UNIFIED_TOP_P = 0.95

BENCHMARK_SPECS: dict[str, dict[str, Any]] = {
    "aime_24": {"n_samples": 16, "num_shards": 1, "kind": "math"},
    "aime_25": {"n_samples": 16, "num_shards": 1, "kind": "math"},
    "aime_26": {"n_samples": 16, "num_shards": 1, "kind": "math"},
    "olympiad_math": {"n_samples": 4, "num_shards": 4, "kind": "math"},
    "lcb_v6": {"n_samples": 4, "num_shards": 2, "kind": "lcb"},
    "guru_193_s4": {"n_samples": 4, "num_shards": 2, "kind": "guru"},
    "gpqa_diamond": {"n_samples": 4, "num_shards": 1, "kind": "gpqa"},
}


def generate_benchmarks(
    method: str,
    adapter_rel_path: str | None,
    bench_shards: list[tuple[str, int, int]],
    model_key: str = "qwen3_4b",
) -> str:
    """Generate one or more (benchmark, shard_idx, num_shards) in a single warm vLLM instance."""
    import torch
    import vllm
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    from vllm import LLM, SamplingParams

    spec = get_model_spec(model_key)
    pending: list[tuple[str, int, int, Path]] = []
    for bname, si, ns in bench_shards:
        out_file = EVALS_DIR / "unified_16k" / method / bname / f"shard_{si}_of_{ns}.jsonl"
        if out_file.is_file() and out_file.stat().st_size > 0:
            print(f"[u16k-gen cache] {method}/{bname} shard {si}/{ns} cached", flush=True)
            continue
        pending.append((bname, si, ns, out_file))

    if not pending:
        return vllm.__version__

    model_dir = spec.local_dir
    assert (model_dir / "config.json").is_file(), f"Missing model snapshot {model_dir}; run prep_all.py --models {spec.key}"
    tokenizer = load_model_tokenizer(spec)
    stop_ids = resolve_stop_token_ids(spec, tokenizer)

    merged_dir: Path | None = None
    serve_model_path = str(model_dir)
    if adapter_rel_path:
        adapter_dir = resolve_adapter_dir(adapter_rel_path)
        assert (adapter_dir / "adapter_config.json").is_file(), f"Missing LoRA adapter at {adapter_dir}"
        merged_dir = Path(f"/tmp/u16k_merged_{method}_{os.getpid()}")
        if merged_dir.exists():
            shutil.rmtree(merged_dir)
        t_m = time.monotonic()
        print(f"[u16k-gen {method}] Merging LoRA {adapter_dir} -> {merged_dir}...", flush=True)
        base_m = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
        merged_m = PeftModel.from_pretrained(base_m, str(adapter_dir)).merge_and_unload()
        if getattr(merged_m, "generation_config", None) is not None and not getattr(merged_m.generation_config, "do_sample", False):
            merged_m.generation_config.temperature = None
            merged_m.generation_config.top_p = None
            merged_m.generation_config.top_k = None
        merged_m.save_pretrained(str(merged_dir))
        tokenizer.save_pretrained(str(merged_dir))
        del merged_m, base_m
        gc.collect()
        print(f"[u16k-gen {method}] Merged LoRA in {time.monotonic() - t_m:.1f}s", flush=True)
        serve_model_path = str(merged_dir)

    llm = None
    try:
        llm = LLM(
            model=serve_model_path,
            skip_tokenizer_init=True,
            dtype="bfloat16",
            max_model_len=20544,
            enable_prefix_caching=True,
            gpu_memory_utilization=0.90,
            max_num_seqs=spec.eval_max_num_seqs,
            disable_log_stats=True,
        )
        for bname, si, ns, out_file in pending:
            b_spec = BENCHMARK_SPECS[bname]
            n_samples = b_spec["n_samples"]
            t0 = time.monotonic()
            data_file = U16K_DATA_DIR / f"{bname}.jsonl"
            all_rows = [json.loads(l) for l in data_file.read_text().splitlines() if l.strip()]
            shard_rows = [r for i, r in enumerate(all_rows) if i % ns == si]

            prompt_ids_list: list[list[int]] = []
            for r in shard_rows:
                p_txt = render_thinking_prompt(tokenizer, r["messages"])
                prompt_ids_list.append(tokenizer.encode(p_txt, add_special_tokens=False)[:4096])

            print(
                f"[u16k-gen {method}/{bname} s{si}/{ns}] ({spec.key}, top_k={spec.eval_top_k}) "
                f"prompts={len(shard_rows)} x n={n_samples} ({len(shard_rows)*n_samples} seqs)",
                flush=True,
            )
            sp_kwargs: dict[str, Any] = {
                "n": n_samples,
                "temperature": UNIFIED_TEMP,
                "top_p": UNIFIED_TOP_P,
                "max_tokens": UNIFIED_MAX_TOKENS,
                "seed": 42,
                "stop_token_ids": stop_ids,
            }
            if spec.eval_top_k > 0:
                sp_kwargs["top_k"] = spec.eval_top_k
            sp = SamplingParams(**sp_kwargs)
            outputs = llm.generate([{"prompt_token_ids": p} for p in prompt_ids_list], sampling_params=sp, use_tqdm=False)

            out_file.parent.mkdir(parents=True, exist_ok=True)
            tmp_file = out_file.parent / f".shard_{si}_of_{ns}.{os.getpid()}.tmp.jsonl"
            total_toks = 0
            with tmp_file.open("w", encoding="utf-8") as f:
                for row, req_out in zip(shard_rows, outputs):
                    samples = []
                    for s_idx, o in enumerate(req_out.outputs):
                        t_ids = list(o.token_ids)
                        total_toks += len(t_ids)
                        samples.append({
                            "sample_idx": s_idx,
                            "completion": tokenizer.decode(t_ids, skip_special_tokens=True),
                            "completion_tokens": len(t_ids),
                            "finish_reason": o.finish_reason,
                            "is_loop": detect_repetition_loop(t_ids, finish_reason=o.finish_reason),
                        })
                    rec = {"index": row["index"], "id": row["id"], "samples": samples}
                    if "domain" in row:
                        rec["domain"] = row["domain"]
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            os.replace(tmp_file, out_file)
            elapsed = time.monotonic() - t0
            print(
                f"[u16k-gen DONE {method}/{bname} s{si}/{ns}] {total_toks:,} toks in {elapsed:.1f}s ({total_toks/max(elapsed,1):.0f} tok/s)",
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
    return vllm.__version__


def score_benchmark(
    method: str,
    benchmark: str,
    max_workers: int = 12,
    vllm_version: str = "0.17.1",
    model_key: str = "qwen3_4b",
) -> dict[str, Any]:
    mspec = get_model_spec(model_key)
    spec = BENCHMARK_SPECS[benchmark]
    b_dir = EVALS_DIR / "unified_16k" / method / benchmark
    summ_file = b_dir / "summary.json"
    if summ_file.is_file():
        return json.loads(summ_file.read_text())

    data_rows = {
        r["index"]: r
        for r in (json.loads(l) for l in (U16K_DATA_DIR / f"{benchmark}.jsonl").read_text().splitlines() if l.strip())
    }
    manifest = json.loads((U16K_DATA_DIR / "manifest.json").read_text())

    gen_rows: dict[int, dict[str, Any]] = {}
    for s_idx in range(spec["num_shards"]):
        sf = b_dir / f"shard_{s_idx}_of_{spec['num_shards']}.jsonl"
        assert sf.is_file(), f"Missing generated shard {sf}"
        for l in sf.read_text().splitlines():
            if l.strip():
                rec = json.loads(l)
                gen_rows[rec["index"]] = rec
    assert len(gen_rows) == len(data_rows), f"{method}/{benchmark}: expected {len(data_rows)} rows, got {len(gen_rows)}"

    if spec["kind"] == "lcb":
        lcb_tasks = []
        for idx in sorted(gen_rows.keys()):
            io_json = data_rows[idx]["input_output_json"]
            for s in gen_rows[idx]["samples"]:
                lcb_tasks.append((idx, s["sample_idx"], io_json, extract_python_code(s["completion"])))
        scored_list = score_lcb_u16k_items(lcb_tasks, max_workers=max_workers)
    else:
        payloads: list[dict[str, Any]] = []
        for idx in sorted(gen_rows.keys()):
            drow = data_rows[idx]
            for s in gen_rows[idx]["samples"]:
                it = {"index": idx, "sample_idx": s["sample_idx"], "completion": s["completion"]}
                if spec["kind"] == "math":
                    it["gold_answers"] = drow["gold_answers"]
                    it["is_aime"] = drow["is_aime"]
                elif spec["kind"] == "gpqa":
                    it["gold_answer"] = drow["gold_answer"]
                else:
                    it["data_source"] = drow["data_source"]
                    it["ground_truth"] = drow["ground_truth"]
                    it["extra_info"] = drow.get("extra_info") or {}
                payloads.append(it)
        if spec["kind"] == "math":
            scored_list = score_u16k_math_items(payloads, max_workers=max_workers)
        elif spec["kind"] == "gpqa":
            scored_list = score_u16k_gpqa_items(payloads)
        else:
            scored_list = score_guru_items(payloads, max_workers=max_workers, timeout_s=60)

    score_map = {(r["index"], r["sample_idx"]): (float(r["score"]), r["error"]) for r in scored_list}

    per_problem = []
    all_exact, all_rewards, all_trunc, all_loops, all_lens, fin_exact = [], [], [], [], [], []
    err_count = 0
    domain_buckets: dict[str, list[float]] = {}

    for idx in sorted(gen_rows.keys()):
        rec = gen_rows[idx]
        p_exacts = []
        for s in rec["samples"]:
            sc, err = score_map[(idx, s["sample_idx"])]
            ex = 1.0 if sc >= 1.0 - 1e-6 else 0.0
            s["reward"] = sc
            s["exact"] = ex
            s["error"] = err
            if err is not None:
                err_count += 1
            p_exacts.append(ex)
            all_exact.append(ex)
            all_rewards.append(sc)
            is_tr = s["finish_reason"] == "length"
            all_trunc.append(1.0 if is_tr else 0.0)
            all_loops.append(1.0 if s["is_loop"] else 0.0)
            all_lens.append(int(s["completion_tokens"]))
            if not is_tr:
                fin_exact.append(ex)
        p_avg = sum(p_exacts) / len(p_exacts)
        if "domain" in rec:
            domain_buckets.setdefault(rec["domain"], []).append(p_avg)
        per_problem.append({
            "index": idx,
            "id": rec["id"],
            "domain": rec.get("domain"),
            "avg_exact": p_avg,
            "any_exact": 1.0 if max(p_exacts) >= 1.0 else 0.0,
            "mean_tokens": statistics.mean(s["completion_tokens"] for s in rec["samples"]),
            "trunc_rate": sum(1 for s in rec["samples"] if s["finish_reason"] == "length") / len(rec["samples"]),
            "samples_meta": [
                {"exact": s["exact"], "reward": s["reward"], "tokens": s["completion_tokens"], "finish_reason": s["finish_reason"], "is_loop": s["is_loop"]}
                for s in rec["samples"]
            ],
        })

    tmp_sf = b_dir / f".scored.{os.getpid()}.tmp.jsonl"
    with tmp_sf.open("w", encoding="utf-8") as f:
        for pp in per_problem:
            f.write(json.dumps(pp, ensure_ascii=False) + "\n")
    os.replace(tmp_sf, b_dir / "scored.jsonl")

    def _pass_at_k_unbiased(n: int, c: int, k: int) -> float:
        if n - c < k:
            return 1.0
        return 1.0 - (math.comb(n - c, k) / math.comb(n, k))

    ks = [k for k in (1, 2, 4, 8, 16) if k <= spec["n_samples"]]
    pass_at_k = {}
    for k in ks:
        vals = [
            _pass_at_k_unbiased(
                len(pp["samples_meta"]),
                sum(1 for s in pp["samples_meta"] if s["exact"] >= 1.0 - 1e-6),
                k,
            )
            for pp in per_problem
        ]
        pass_at_k[f"pass@{k}"] = round(100.0 * sum(vals) / max(1, len(vals)), 2)

    git_sha = ""
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    except Exception:
        pass

    summary = {
        "method": method,
        "benchmark": benchmark,
        "n_problems": len(per_problem),
        "n_samples": spec["n_samples"],
        "avg_at_k_exact": round(100.0 * (sum(all_exact) / max(1, len(all_exact))), 2),
        "avg_at_k_reward": round(100.0 * (sum(all_rewards) / max(1, len(all_rewards))), 2),
        "pass_at_k_any": round(100.0 * (sum(p["any_exact"] for p in per_problem) / max(1, len(per_problem))), 2),
        "pass_at_k": pass_at_k,
        "non_trunc_exact": round(100.0 * (sum(fin_exact) / max(1, len(fin_exact))), 2),
        "truncation_rate": round(100.0 * (sum(all_trunc) / max(1, len(all_trunc))), 2),
        "loop_rate": round(100.0 * (sum(all_loops) / max(1, len(all_loops))), 2),
        "mean_tokens": round(statistics.mean(all_lens), 1) if all_lens else 0.0,
        "errors": err_count,
        "domains": {d: round(100.0 * statistics.mean(vs), 2) for d, vs in sorted(domain_buckets.items())},
        "meta": {
            "git_sha": git_sha,
            "model_key": mspec.key,
            "model_id": f"{mspec.hf_repo}@{mspec.revision[:12]}",
            "vllm_version": vllm_version,
            "temperature": UNIFIED_TEMP,
            "top_p": UNIFIED_TOP_P,
            "top_k": mspec.eval_top_k,
            "max_tokens": UNIFIED_MAX_TOKENS,
            "benchmark_ids_sha256": manifest["hashes"].get(benchmark),
        },
    }
    atomic_write_json(summ_file, summary)
    pk_str = "/".join(f"@{k}={v:.1f}%" for k, v in ((int(kk.split("@")[1]), vv) for kk, vv in pass_at_k.items()))
    print(
        f"[u16k-SCORED {method}/{benchmark}] avg@{spec['n_samples']}={summary['avg_at_k_exact']:.2f}% "
        f"(pass[{pk_str}], fin={summary['non_trunc_exact']:.1f}%, trunc={summary['truncation_rate']:.1f}%, "
        f"len={summary['mean_tokens']:.0f}, err={err_count})",
        flush=True,
    )
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["gen", "score", "all"], default="all")
    p.add_argument("--model", default="qwen3_4b", choices=sorted(MODEL_SPECS.keys()))
    p.add_argument("--method", required=True)
    p.add_argument("--adapter-rel-path", default="")
    p.add_argument(
        "--benchmarks",
        default="guru_193_s4,olympiad_math,aime_24,aime_25,aime_26,lcb_v6,gpqa_diamond",
    )
    p.add_argument("--shard-idx", type=int, default=-1, help="If >=0, generate only this shard index for the single benchmark")
    p.add_argument("--verify-workers", type=int, default=12)
    args = p.parse_args()

    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    for b in benches:
        assert b in BENCHMARK_SPECS, f"Unknown benchmark {b}"

    vllm_ver = "0.17.1"
    if args.mode in {"gen", "all"}:
        bench_shards: list[tuple[str, int, int]] = []
        for b in benches:
            ns = BENCHMARK_SPECS[b]["num_shards"]
            if args.shard_idx >= 0:
                assert len(benches) == 1, "--shard-idx requires a single benchmark"
                bench_shards.append((b, args.shard_idx, ns))
            else:
                for si in range(ns):
                    bench_shards.append((b, si, ns))
        vllm_ver = generate_benchmarks(args.method, args.adapter_rel_path or None, bench_shards, model_key=args.model)

    if args.mode in {"score", "all"}:
        results = {}
        for b in benches:
            results[b] = score_benchmark(args.method, b, max_workers=args.verify_workers, vllm_version=vllm_ver, model_key=args.model)
        print(f"\n=== U16K SUMMARY ({args.method}) ===", flush=True)
        for b, s in results.items():
            print(f"  {b:<16} avg@{s['n_samples']}={s['avg_at_k_exact']:6.2f}% | pass={s['pass_at_k']} | err={s['errors']}", flush=True)


if __name__ == "__main__":
    main()
