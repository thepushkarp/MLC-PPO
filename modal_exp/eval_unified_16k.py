"""Unified Full-Horizon 16k Evaluation Suite on Modal (H200 + gVisor CPU grading).

Evaluates saved Base + Step 3 + Step 4 LoRA checkpoints under ONE uniform decoding protocol
matching Qwen3's official eval settings and our exact 16,384-token training cap:
  T = 0.6, top_p = 0.95, top_k = 20, max_tokens = 16,384

Benchmarks:
  1. aime_24       (HuggingFaceH4/aime_2024, 30 problems, avg@16)
  2. aime_25       (math-ai/aime25, 30 problems, avg@16)
  3. aime_26       (MathArena/aime_2026, 30 problems, avg@16 — post-cutoff zero-contamination!)
  4. olympiad_math (Hothan/OlympiadBench OE_TO_maths_en_COMP, deduped vs GURU train, avg@4)
  5. lcb_v6        (livecodebench/code_generation_lite release_v6 >= 2024-10-01, deduped vs GURU train, avg@4)
  6. guru_193_s4   (pinned held-out GURU-193 non-science, avg@4)

Features:
  - Per-(checkpoint, benchmark, shard) caching on Modal Volume `/vol/evals/unified_16k/`
  - Prefix caching ON in vLLM 0.17.1 (major speedup for avg@16 / avg@4!)
  - Isolated network-blocked gVisor CPU grading workers
  - Remote cloud orchestrator (`run_unified_16k_remote`) so `--detach` survives laptop sleep
  - Full W&B logging into project `mlc-ppo-mcpo`
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import pickle
import re
import statistics
import subprocess
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import modal

from modal_exp.common import (
    QWEN3_4B_MODEL,
    QWEN3_4B_REV,
    VOLUME_NAME,
    WANDB_PROJECT,
    detect_repetition_loop,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
UNIFIED_MAX_TOKENS = 16384
UNIFIED_TEMP = 0.6
UNIFIED_TOP_P = 0.95
UNIFIED_TOP_K = 20
QWEN3_EOS_ID = 151645

BENCHMARK_SPECS: dict[str, dict[str, Any]] = {
    "aime_24": {"n_samples": 16, "num_shards": 1, "kind": "math"},
    "aime_25": {"n_samples": 16, "num_shards": 1, "kind": "math"},
    "aime_26": {"n_samples": 16, "num_shards": 1, "kind": "math"},
    "olympiad_math": {"n_samples": 4, "num_shards": 4, "kind": "math"},
    "lcb_v6": {"n_samples": 4, "num_shards": 2, "kind": "lcb"},
    "guru_193_s4": {"n_samples": 4, "num_shards": 2, "kind": "guru"},
    "gpqa_diamond": {"n_samples": 4, "num_shards": 1, "kind": "gpqa"},
}

CORE8_CHECKPOINTS: list[tuple[str, str | None, int]] = [
    ("base", None, 42),
    ("step3_final_head_bs32", "runs/step3_final_head_10m_bs32_s42/final", 42),
    ("step3_poise_l19_bs32", "runs/step3_poise_l19_10m_bs32_s42/final", 42),
    ("step4_batch_loo_bs32_s42", "runs/step4_batch_loo_10m_bs32_s42/final", 42),
    ("step3_prompt_v0_bs32", "runs/step3_prompt_v0_10m_bs32_s42/final", 42),
    ("step4_prompt_v0_bs32_s43", "runs/step4_prompt_v0_10m_bs32_s43/final", 43),
    ("step3_mean_mcpo_bs32", "runs/step3_mean_mcpo_10m_bs32_s42/final", 42),
    ("step4_mean_mcpo_bs32_s43", "runs/step4_mean_mcpo_10m_bs32_s43/final", 43),
]

ALL11_CHECKPOINTS: list[tuple[str, str | None, int]] = CORE8_CHECKPOINTS + [
    ("step3_l19_mlp_bs32", "runs/step3_l19_mlp_10m_bs32_s42/final", 42),
    ("step4_mean_mcpo_tokensum_bs32_s42", "runs/step4_mean_mcpo_tokensum_10m_bs32_s42/final", 42),
    ("step4_mean_mcpo_vosb_bs32_s42", "runs/step4_mean_mcpo_vosb_10m_bs32_s42/final", 42),
    ("step5_dr_grpo_bs32_s42", "runs/step5_dr_grpo_10m_bs32_s42/final", 42),
    ("step5_l19_v0_bs32_s42", "runs/step5_l19_v0_10m_bs32_s42/final", 42),
]

app = modal.App("mlc-ppo-eval-unified-16k")
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")
wandb_secret = modal.Secret.from_name("wandb-secret")

# 1. Prep + orchestrator + W&B logging image (CPU)
prep_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "datasets>=3.0.0",
        "huggingface-hub>=0.29.0",
        "pyarrow>=18.0.0",
        "wandb>=0.19.0",
    )
    .add_local_dir(str(REPO_ROOT / "modal_exp"), remote_path="/opt/repo/modal_exp", copy=True)
    .env({"PYTHONPATH": "/opt/repo"})
)

# 2. Fast vLLM 0.17.1 B200 generation image (CUDA 12.8 devel for Blackwell FlashInfer + merged LoRA + prefix caching)
vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "build-essential")
    .run_commands(
        "pip install --no-cache-dir vllm==0.17.1",
        "pip install --no-cache-dir peft>=0.14.0 accelerate>=1.2.0 transformers>=4.51.0 huggingface-hub>=0.29.0",
    )
    .add_local_dir(str(REPO_ROOT / "modal_exp"), remote_path="/opt/repo/modal_exp", copy=True)
    .env({
        "CUDA_HOME": "/usr/local/cuda",
        "PYTHONPATH": "/opt/repo",
        "TOKENIZERS_PARALLELISM": "false",
        "VLLM_NO_USAGE_STATS": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    })
)

# 3. Network-blocked gVisor CPU verifier image (GURU + math-verify + official LiveCodeBench runner)
verifier_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "util-linux")
    .pip_install(
        "numpy==2.3.5",
        "sympy>=1.13",
        "math-verify==0.9.0",
        "latex2sympy2-extended==1.11.0",
        "antlr4-python3-runtime==4.13.2",
        "pydantic>=2.0",
        "requests>=2.31",
        "pytest>=8.0",
        "tqdm>=4.66",
    )
    .run_commands(
        "git clone --depth 1 https://github.com/LiveCodeBench/LiveCodeBench.git /opt/lcb",
        "python -c 'import sys; sys.path.insert(0, \"/opt/lcb\"); "
        "from lcb_runner.evaluation.compute_code_generation_metrics import check_correctness; "
        "from math_verify import parse, verify; "
        "assert verify(parse(\"\\\\boxed{42}\"), parse(\"42\")); "
        "print(\"Verifier image (GURU + math-verify + LCB) OK!\")'",
    )
    .add_local_dir(str(REPO_ROOT / "guru_experiment"), remote_path="/opt/guru", copy=True)
    .add_local_dir(str(REPO_ROOT / "modal_exp"), remote_path="/opt/repo/modal_exp", copy=True)
    .env({"PYTHONPATH": "/opt/repo:/opt/lcb"})
)


# ---------------------------------------------------------------------------
# Pure text dedup & answer-extraction helpers
# ---------------------------------------------------------------------------

def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s.lower())).strip()


def _word_ngrams(s: str, n: int = 13) -> set[str]:
    words = _norm_text(s).split()
    if len(words) < n:
        return {_norm_text(s)} if words else set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def _extract_last_boxed(text: str) -> str | None:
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


def _extract_python_code(text: str) -> str:
    # Strip <think>...</think> reasoning block if present
    if "</think>" in text:
        text = text.split("</think>")[-1]
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def _grade_math_single(completion: str, gold_answers: list[str], is_aime: bool = False) -> float:
    from math_verify import parse, verify

    tail = completion.split("</think>")[-1] if "</think>" in completion else completion
    boxed = _extract_last_boxed(tail)
    cand_str = boxed if boxed is not None else tail[-512:]

    if is_aime:
        # Exact integer comparison (strip leading zeros, e.g., "042" == "42")
        gold_ints = set()
        for g in gold_answers:
            m = re.search(r"-?\d+", str(g).strip())
            if m:
                gold_ints.add(int(m.group(0)))
        if boxed is not None:
            cleaned = re.sub(r"[,\s\$]", "", boxed)
            if re.fullmatch(r"-?\d+", cleaned):
                return 1.0 if int(cleaned) in gold_ints else 0.0

    # General symbolic grading via math_verify
    try:
        parsed_pred = parse(f"\\boxed{{{cand_str}}}" if boxed is not None else cand_str)
        for g in gold_answers:
            g_str = str(g).strip()
            for g_fmt in (f"${g_str}$", g_str):
                try:
                    if verify(parse(g_fmt), parsed_pred):
                        return 1.0
                except Exception:
                    continue
    except Exception:
        pass
    return 0.0


def _grade_gpqa_single(completion: str, gold_answer: str) -> float:
    """Deterministic GPQA Diamond multiple-choice grader (A-D, zero random guessing)."""
    gold = str(gold_answer).strip().upper()
    if not gold:
        return 0.0
    if "</think>" in completion:
        tail = completion.split("</think>")[-1]
    elif "<think>" in completion:
        # Truncated inside reasoning block before emitting a final answer
        return 0.0
    else:
        tail = completion

    def _clean_letter(raw: str | None) -> str | None:
        if not raw:
            return None
        s = raw.strip()
        # Unwrap common LaTeX wrappers like \text{A}, \mathrm{B}, \mathbf{C}, $A$
        for _ in range(3):
            s = re.sub(r"^\\(?:text|mathrm|mathbf|textbf|boldsymbol|rm|bf)\s*\{(.*)\}$", r"\1", s.strip())
            s = s.strip().strip("$").strip()
        m = re.fullmatch(r"\(?([A-D])\)?\.?", s, flags=re.IGNORECASE)
        if m:
            return m.group(1).upper()
        # Handle "\boxed{A) ...}" or "\boxed{Option A}"
        m2 = re.match(r"^(?:option\s+)?\(?([A-D])(?:\)|\.|\s|$)", s, flags=re.IGNORECASE)
        if m2:
            return m2.group(1).upper()
        return None

    boxed = _extract_last_boxed(tail)
    pred = _clean_letter(boxed)
    if pred is None:
        # Fallback to explicit answer statements in the post-think tail
        matches = re.findall(
            r"(?i)(?:final\s+answer|the\s+correct\s+answer\s+is|the\s+answer\s+is|answer)\s*(?::|is)?\s*\*?\*?\s*\$?(?:\\(?:text|mathrm|mathbf)\{)?\(?([A-D])\)?(?:\})?\$?\*?\*?(?:\b|\)|\.|$)",
            tail,
        )
        if matches:
            pred = matches[-1].upper()
    return 1.0 if pred == gold else 0.0


def _decode_lcb_private_tests(raw: str) -> list[dict[str, Any]]:
    if not raw:
        return []
    try:
        return json.loads(raw)
    except Exception:
        pass
    try:
        return json.loads(pickle.loads(zlib.decompress(base64.b64decode(raw.encode("utf-8")))))
    except Exception:
        return []


def _build_lcb_prompt(row: dict[str, Any]) -> str:
    q = str(row["question_content"]).strip()
    starter = str(row.get("starter_code") or "").strip()
    if starter:
        return (
            "You are an expert Python programmer. You will be given a question (problem specification) "
            "and will generate a correct Python program that matches the specification and passes all tests.\n\n"
            f"### Question:\n{q}\n\n"
            "### Format: You will use the following starter code to write the solution to the problem "
            "and enclose your code within delimiters.\n"
            f"```python\n{starter}\n```\n\n"
            "### Answer: (use the provided format with backticks)\n"
        )
    return (
        "You are an expert Python programmer. You will be given a question (problem specification) "
        "and will generate a correct Python program that matches the specification and passes all tests.\n\n"
        f"### Question:\n{q}\n\n"
        "### Format: Read the inputs from stdin solve the problem and write the answer to stdout "
        "(do not directly test on the sample inputs). Enclose your code within delimiters as follows. "
        "Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.\n"
        "```python\n# YOUR CODE HERE\n```\n\n"
        "### Answer: (use the provided format with backticks)\n"
    )


# ---------------------------------------------------------------------------
# 1. Dataset Preparation + Contamination Dedup (CPU, cached permanently on /vol)
# ---------------------------------------------------------------------------

@app.function(
    image=prep_image,
    cpu=4,
    memory=8192,
    timeout=900,
    volumes={"/vol": vol},
    secrets=[hf_secret],
)
def prepare_unified_datasets(lcb_min_date: str = "2024-10-01", force_rebuild: bool = False) -> dict[str, Any]:
    """Download, normalize, deduplicate against GURU train, and hash all 6 unified 16k benchmarks."""
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    vol.reload()
    os.environ["HF_HOME"] = "/vol/hf_cache"
    out_root = Path("/vol/unified_16k_data")
    meta_path = out_root / "manifest.json"
    def _prep_gpqa_diamond(out_dir: Path, mf: dict[str, Any], train_norm: set[str], train_ngrams: set[str]) -> None:
        import pyarrow.parquet as pq

        gpqa_pq = Path("/vol/poise_eval_data/offline_eval/stem__gpqa_diamond_198.parquet")
        assert gpqa_pq.is_file(), f"Missing {gpqa_pq}; run step1_verify.py first."
        tbl = pq.read_table(gpqa_pq)
        items_gpqa: list[dict[str, Any]] = []
        gpqa_dropped = 0
        for i in range(tbl.num_rows):
            row = {c: tbl[c][i].as_py() for c in tbl.column_names}
            p_raw = row["prompt"]
            if isinstance(p_raw, list):
                msgs = [{"role": str(m.get("role", "user")), "content": str(m.get("content", ""))} for m in p_raw]
            else:
                msgs = [{"role": "user", "content": str(p_raw)}]
            q_txt = " ".join(m["content"] for m in msgs)
            if train_norm:
                nt = _norm_text(q_txt)
                ngs = _word_ngrams(q_txt, 13)
                is_c = nt in train_norm or (bool(ngs) and (sum(1 for g in ngs if g in train_ngrams) / len(ngs)) >= 0.30)
                if is_c:
                    gpqa_dropped += 1
                    continue
            rm = row.get("reward_model") or {}
            gt = rm.get("ground_truth") if isinstance(rm, dict) else row.get("ground_truth")
            assert gt is not None and str(gt).strip(), f"Missing GPQA ground_truth on row {i}: {row.keys()}"
            items_gpqa.append({
                "id": f"gpqa_{i}",
                "data_source": str(row.get("data_source", "stem__gpqa_diamond")),
                "messages": msgs,
                "gold_answer": str(gt).strip().upper(),
                "extra_info": row.get("extra_info") or {},
            })
        assert len(items_gpqa) == 198, f"Expected 198 GPQA Diamond rows, got {len(items_gpqa)}"
        p = out_dir / "gpqa_diamond.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for idx, it in enumerate(items_gpqa):
                it["index"] = idx
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        h = hashlib.sha256("\n".join(str(it["id"]) for it in items_gpqa).encode()).hexdigest()[:16]
        mf.setdefault("counts", {})["gpqa_diamond"] = len(items_gpqa)
        mf.setdefault("hashes", {})["gpqa_diamond"] = h
        mf.setdefault("dedup_dropped", {})["gpqa_diamond"] = gpqa_dropped
        print(f"[prep] Saved gpqa_diamond: n={len(items_gpqa)} sha={h} (dedup dropped {gpqa_dropped})", flush=True)

    if meta_path.is_file() and not force_rebuild:
        meta = json.loads(meta_path.read_text())
        if all((out_root / f"{b}.jsonl").is_file() for b in BENCHMARK_SPECS):
            print("[prep] Using cached unified_16k_data manifest:", json.dumps(meta["counts"]), flush=True)
            return meta
        # Incremental add: if only gpqa_diamond is missing, preserve existing 6 benchmark files/hashes untouched!
        orig6 = ("aime_24", "aime_25", "aime_26", "olympiad_math", "lcb_v6", "guru_193_s4")
        if all((out_root / f"{b}.jsonl").is_file() for b in orig6) and not (out_root / "gpqa_diamond.jsonl").is_file():
            train_path = Path("/vol/work/runs/guru_4b/train_noscience.jsonl")
            t_norm: set[str] = set()
            t_ng: set[str] = set()
            if train_path.is_file():
                with train_path.open("r", encoding="utf-8") as f:
                    for line in f:
                        row = json.loads(line)
                        p_txt = " ".join(str(m.get("content", "")) for m in row["prompt"]) if isinstance(row.get("prompt"), list) else str(row.get("prompt", ""))
                        t_norm.add(_norm_text(p_txt))
                        t_ng.update(_word_ngrams(p_txt, 13))
            _prep_gpqa_diamond(out_root, meta, t_norm, t_ng)
            meta_path.write_text(json.dumps(meta, indent=2))
            vol.commit()
            return meta

    out_root.mkdir(parents=True, exist_ok=True)

    # Load GURU training prompts for contamination deduplication
    train_path = Path("/vol/work/runs/guru_4b/train_noscience.jsonl")
    assert train_path.is_file(), f"Missing {train_path}; run step1_verify.py first."
    guru_train_norm: set[str] = set()
    guru_train_ngrams: set[str] = set()
    with train_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            p_txt = ""
            if isinstance(row.get("prompt"), list):
                p_txt = " ".join(str(m.get("content", "")) for m in row["prompt"])
            else:
                p_txt = str(row.get("prompt", ""))
            guru_train_norm.add(_norm_text(p_txt))
            guru_train_ngrams.update(_word_ngrams(p_txt, 13))
    print(f"[prep] Indexed {len(guru_train_norm)} GURU train prompts ({len(guru_train_ngrams):,} 13-grams) for dedup.", flush=True)

    def _is_contaminated(text: str) -> bool:
        nt = _norm_text(text)
        if nt in guru_train_norm:
            return True
        ngs = _word_ngrams(text, 13)
        if not ngs:
            return False
        hits = sum(1 for g in ngs if g in guru_train_ngrams)
        return (hits / len(ngs)) >= 0.30

    MATH_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
    manifest: dict[str, Any] = {"counts": {}, "hashes": {}, "dedup_dropped": {}, "lcb_min_date": lcb_min_date}

    def _save_bench(name: str, items: list[dict[str, Any]]) -> None:
        p = out_root / f"{name}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for idx, it in enumerate(items):
                it["index"] = idx
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        h = hashlib.sha256("\n".join(str(it["id"]) for it in items).encode()).hexdigest()[:16]
        manifest["counts"][name] = len(items)
        manifest["hashes"][name] = h
        print(f"[prep] Saved {name}: n={len(items)} sha={h}", flush=True)

    # 1. AIME '24
    ds24 = load_dataset("HuggingFaceH4/aime_2024", split="train")
    items24 = [
        {
            "id": f"aime24_{row.get('id', i)}",
            "messages": [{"role": "user", "content": str(row["problem"]).strip() + MATH_SUFFIX}],
            "gold_answers": [str(row["answer"]).strip()],
            "is_aime": True,
        }
        for i, row in enumerate(ds24)
    ]
    _save_bench("aime_24", items24)

    # 2. AIME '25 (load from math-ai/aime25)
    ds25 = load_dataset("math-ai/aime25", split="test")
    items25 = [
        {
            "id": f"aime25_{row.get('id', i)}",
            "messages": [{"role": "user", "content": str(row["problem"]).strip() + MATH_SUFFIX}],
            "gold_answers": [str(row["answer"]).strip()],
            "is_aime": True,
        }
        for i, row in enumerate(ds25)
    ]
    _save_bench("aime_25", items25)

    # 3. AIME '26 (post-cutoff zero-contamination! MathArena/aime_2026)
    ds26_dict = load_dataset("MathArena/aime_2026")
    split26 = "train" if "train" in ds26_dict else next(iter(ds26_dict.keys()))
    ds26 = ds26_dict[split26]
    items26 = []
    for i, row in enumerate(ds26):
        prob = str(row.get("problem") or row.get("question") or "").strip()
        ans = str(row.get("answer") or row.get("final_answer") or "").strip()
        assert prob and ans, f"Unexpected MathArena/aime_2026 schema: {list(row.keys())}"
        items26.append({
            "id": f"aime26_{row.get('problem_idx', row.get('id', i))}",
            "messages": [{"role": "user", "content": prob + MATH_SUFFIX}],
            "gold_answers": [ans],
            "is_aime": True,
        })
    _save_bench("aime_26", items26)

    # 4. OlympiadBench (OE_TO_maths_en_COMP, deduped vs GURU train)
    ds_oly = load_dataset("Hothan/OlympiadBench", "OE_TO_maths_en_COMP", split="train")
    items_oly = []
    oly_dropped = 0
    for i, row in enumerate(ds_oly):
        q = str(row["question"]).strip()
        if _is_contaminated(q):
            oly_dropped += 1
            continue
        fa = row.get("final_answer")
        golds = [str(x).strip() for x in fa] if isinstance(fa, list) else [str(fa).strip()]
        items_oly.append({
            "id": f"olympiad_{row.get('id', i)}",
            "messages": [{"role": "user", "content": q + MATH_SUFFIX}],
            "gold_answers": golds,
            "is_aime": False,
        })
    manifest["dedup_dropped"]["olympiad_math"] = oly_dropped
    print(f"[prep] OlympiadBench dedup dropped {oly_dropped}/{len(ds_oly)} overlapping rows", flush=True)
    _save_bench("olympiad_math", items_oly)

    # 5. LiveCodeBench v6 (download release_v6 jsonls directly from HF to avoid deprecated dataset scripts!)
    lcb_files = ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"]
    raw_lcb_rows = []
    for lf in lcb_files:
        p_local = hf_hub_download(
            repo_id="livecodebench/code_generation_lite",
            filename=lf,
            repo_type="dataset",
        )
        with open(p_local, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    raw_lcb_rows.append(json.loads(line))
    seen_qids: set[str] = set()
    items_lcb = []
    lcb_dropped = 0
    for row in raw_lcb_rows:
        qid = str(row.get("question_id") or row.get("contest_id", ""))
        if qid in seen_qids:
            continue
        seen_qids.add(qid)
        cdate = str(row.get("contest_date") or "")[:10]
        if cdate < lcb_min_date:
            continue
        if _is_contaminated(str(row.get("question_content", ""))):
            lcb_dropped += 1
            continue
        pub_tests = json.loads(row["public_test_cases"]) if isinstance(row.get("public_test_cases"), str) else (row.get("public_test_cases") or [])
        priv_tests = _decode_lcb_private_tests(row.get("private_test_cases", "")) if isinstance(row.get("private_test_cases"), str) else (row.get("private_test_cases") or [])
        all_tests = pub_tests + priv_tests
        if not all_tests:
            continue
        meta_obj = json.loads(row["metadata"]) if isinstance(row.get("metadata"), str) and row["metadata"].strip() else (row.get("metadata") or {})
        fn_name = meta_obj.get("func_name") if isinstance(meta_obj, dict) else None
        in_out = {
            "inputs": [t["input"] for t in all_tests],
            "outputs": [t["output"] for t in all_tests],
        }
        if fn_name:
            in_out["fn_name"] = fn_name
        items_lcb.append({
            "id": f"lcb_{qid}",
            "contest_date": cdate,
            "difficulty": row.get("difficulty", ""),
            "platform": row.get("platform", ""),
            "messages": [{"role": "user", "content": _build_lcb_prompt(row)}],
            "input_output_json": json.dumps(in_out),
        })
    manifest["dedup_dropped"]["lcb_v6"] = lcb_dropped
    print(f"[prep] LiveCodeBench v6 (>= {lcb_min_date}) kept {len(items_lcb)} problems (dedup dropped {lcb_dropped})", flush=True)
    _save_bench("lcb_v6", items_lcb)

    # 6. GURU-193 (non-science held-out split cached in Step 1)
    guru_path = Path("/vol/work/runs/guru_1p5b/prepared/test_4k.jsonl")
    assert guru_path.is_file(), f"Missing {guru_path}"
    items_guru = []
    with guru_path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            if str(row.get("domain", "")).lower() == "science":
                continue
            p_raw = row["prompt"]
            msgs = p_raw if isinstance(p_raw, list) else [{"role": "user", "content": str(p_raw)}]
            items_guru.append({
                "id": str(row.get("id", f"guru_{i}")),
                "domain": row["domain"],
                "data_source": row["data_source"],
                "messages": msgs,
                "ground_truth": row["ground_truth"],
                "extra_info": row.get("extra_info") or {},
            })
    assert len(items_guru) == 193, f"Expected 193 non-science GURU rows, got {len(items_guru)}"
    _save_bench("guru_193_s4", items_guru)

    # 7. GPQA Diamond (198 questions, exact POISE parquet)
    _prep_gpqa_diamond(out_root, manifest, guru_train_norm, guru_train_ngrams)

    meta_path.write_text(json.dumps(manifest, indent=2))
    vol.commit()
    return manifest


# ---------------------------------------------------------------------------
# 2. B200 vLLM Generation Worker (1 shard per call, merged LoRA + high concurrency)
# ---------------------------------------------------------------------------

@app.function(
    image=vllm_image,
    gpu="B200",
    cpu=2,
    memory=32768,
    timeout=60 * 120,
    volumes={"/vol": vol},
)
def generate_benchmark_shard(
    method: str,
    adapter_rel_path: str | None,
    benchmark: str,
    shard_idx: int,
    num_shards: int,
    n_samples: int,
) -> dict[str, Any]:
    """Generate `n_samples` completions per prompt at T=0.6, top_p=0.95, top_k=20, 16k cap."""
    import gc
    import shutil
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    vol.reload()
    out_dir = Path(f"/vol/evals/unified_16k/{method}/{benchmark}")
    out_file = out_dir / f"shard_{shard_idx}_of_{num_shards}.jsonl"
    if out_file.is_file() and out_file.stat().st_size > 0:
        n_lines = sum(1 for _ in out_file.open("r", encoding="utf-8"))
        print(f"[gen-cache] {method}/{benchmark} shard {shard_idx}/{num_shards}: {n_lines} rows cached", flush=True)
        return {"method": method, "benchmark": benchmark, "shard_idx": shard_idx, "file": str(out_file), "cached": True, "elapsed_s": 0.0, "vllm_version": vllm.__version__}

    t0 = time.monotonic()
    data_file = Path(f"/vol/unified_16k_data/{benchmark}.jsonl")
    all_rows = [json.loads(l) for l in data_file.read_text().splitlines() if l.strip()]
    shard_rows = [r for i, r in enumerate(all_rows) if i % num_shards == shard_idx]

    model_dir = Path("/vol/models/qwen3_4b_1cfa9a720891")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    prompt_ids_list: list[list[int]] = []
    for r in shard_rows:
        p_txt = tokenizer.apply_chat_template(
            r["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        p_ids = tokenizer.encode(p_txt, add_special_tokens=False)
        if len(p_ids) > 4096:
            p_ids = p_ids[:4096]
        prompt_ids_list.append(p_ids)

    max_prompt_len = max((len(p) for p in prompt_ids_list), default=512)
    max_model_len = max(18432, max_prompt_len + UNIFIED_MAX_TOKENS + 64)

    merged_dir: Path | None = None
    serve_model_path = str(model_dir)
    if adapter_rel_path:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM

        adapter_dir = Path("/vol") / adapter_rel_path
        assert (adapter_dir / "adapter_config.json").is_file(), f"Missing LoRA adapter at {adapter_dir}"
        merged_dir = Path(f"/tmp/merged_{method}_{benchmark}_s{shard_idx}")
        if merged_dir.exists():
            shutil.rmtree(merged_dir)
        t_merge = time.monotonic()
        print(f"[gen {method}/{benchmark} s{shard_idx}/{num_shards}] Merging LoRA {adapter_dir} -> {merged_dir}...", flush=True)
        base_m = AutoModelForCausalLM.from_pretrained(
            str(model_dir), torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
        )
        merged_m = PeftModel.from_pretrained(base_m, str(adapter_dir)).merge_and_unload()
        merged_m.save_pretrained(str(merged_dir))
        tokenizer.save_pretrained(str(merged_dir))
        del merged_m, base_m
        gc.collect()
        print(f"[gen {method}/{benchmark} s{shard_idx}/{num_shards}] Merged LoRA in {time.monotonic() - t_merge:.1f}s", flush=True)
        serve_model_path = str(merged_dir)

    llm_kwargs: dict[str, Any] = {
        "model": serve_model_path,
        "skip_tokenizer_init": True,
        "dtype": "bfloat16",
        "max_model_len": max_model_len,
        "enable_prefix_caching": True,
        "gpu_memory_utilization": 0.90,
        "max_num_seqs": 256,
        "disable_log_stats": True,
    }

    print(
        f"[gen {method}/{benchmark} s{shard_idx}/{num_shards}] B200 prompts={len(shard_rows)} x n={n_samples} "
        f"({len(shard_rows)*n_samples} seqs, max_num_seqs=256, max_model_len={max_model_len}, vllm={vllm.__version__})",
        flush=True,
    )
    try:
        llm = LLM(**llm_kwargs)
        sp = SamplingParams(
            n=n_samples,
            temperature=UNIFIED_TEMP,
            top_p=UNIFIED_TOP_P,
            top_k=UNIFIED_TOP_K,
            max_tokens=UNIFIED_MAX_TOKENS,
            seed=42,
            stop_token_ids=[QWEN3_EOS_ID],
        )
        vllm_inputs = [{"prompt_token_ids": p_ids} for p_ids in prompt_ids_list]
        outputs = llm.generate(vllm_inputs, sampling_params=sp, use_tqdm=False)
    finally:
        if merged_dir is not None and merged_dir.exists():
            shutil.rmtree(merged_dir, ignore_errors=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_file = out_dir / f".shard_{shard_idx}_of_{num_shards}.tmp.jsonl"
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
    tmp_file.replace(out_file)
    vol.commit()

    elapsed = time.monotonic() - t0
    print(
        f"[gen DONE {method}/{benchmark} s{shard_idx}/{num_shards}] {total_toks:,} toks in {elapsed:.1f}s ({total_toks/max(elapsed,1):.0f} tok/s)",
        flush=True,
    )
    return {
        "method": method,
        "benchmark": benchmark,
        "shard_idx": shard_idx,
        "file": str(out_file),
        "cached": False,
        "elapsed_s": round(elapsed, 1),
        "total_tokens": total_toks,
        "vllm_version": vllm.__version__,
    }


# ---------------------------------------------------------------------------
# 3. Isolated Network-Blocked gVisor CPU Grading Workers
# ---------------------------------------------------------------------------

@app.function(image=verifier_image, cpu=2, memory=4096, timeout=600, block_network=True)
def score_math_chunk(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for it in items:
        sc = _grade_math_single(it["completion"], it["gold_answers"], is_aime=bool(it.get("is_aime")))
        out.append({"index": it["index"], "sample_idx": it["sample_idx"], "score": sc, "error": None})
    return out


@app.function(image=verifier_image, cpu=2, memory=4096, timeout=300, block_network=True)
def score_gpqa_chunk(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for it in items:
        sc = _grade_gpqa_single(it["completion"], it["gold_answer"])
        out.append({"index": it["index"], "sample_idx": it["sample_idx"], "score": sc, "error": None})
    return out


_LCB_SUBPROC_CODE = """
import json, sys
sys.path.insert(0, "/opt/lcb")
from lcb_runner.evaluation.compute_code_generation_metrics import check_correctness
req = json.loads(sys.stdin.read())
res, _meta = check_correctness({"input_output": req["input_output"]}, req["code"], timeout=6, debug=False)
ok = bool(isinstance(res, list) and len(res) > 0 and all(x is True or x == 1 for x in res))
print(json.dumps({"passed": 1.0 if ok else 0.0}))
"""


@app.function(image=verifier_image, cpu=2, memory=4096, timeout=1200, block_network=True)
def score_lcb_chunk(problem_batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": "/tmp",
        "TMPDIR": "/tmp",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "PYTHONPATH": "/opt/lcb",
    }
    out = []
    for prob in problem_batch:
        idx = prob["index"]
        io_json = zlib.decompress(prob["io_zlib"]).decode("utf-8")
        for s_item in prob["samples"]:
            code = s_item["code"]
            err = None
            passed = 0.0
            if not code:
                out.append({"index": idx, "sample_idx": s_item["sample_idx"], "score": 0.0, "error": None})
                continue
            try:
                req = json.dumps({"input_output": io_json, "code": code})
                p = subprocess.run(
                    ["prlimit", "--as=2147483648", "--", "/usr/local/bin/python3", "-c", _LCB_SUBPROC_CODE],
                    input=req,
                    text=True,
                    capture_output=True,
                    timeout=25,
                    env=env,
                )
                if p.returncode == 0 and p.stdout.strip():
                    payload = json.loads(p.stdout.strip().splitlines()[-1])
                    passed = float(payload.get("passed", 0.0))
                elif p.returncode != 0:
                    passed = 0.0
            except subprocess.TimeoutExpired:
                passed = 0.0
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
            out.append({"index": idx, "sample_idx": s_item["sample_idx"], "score": passed, "error": err})
    return out


@app.function(image=verifier_image, cpu=2, memory=4096, timeout=900, block_network=True)
def score_guru_chunk_u16k(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": "/tmp",
        "TMPDIR": "/tmp",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "PYTHONPATH": "/opt/guru/vendor",
        "CODER1_EXEC": "unsafe_local",
        "CONDA_BIN_PATH": "/usr/local/bin",
    }
    out = []
    for it in items:
        req = {
            "data_source": it["data_source"],
            "solution": it["completion"],
            "ground_truth": it["ground_truth"],
            "extra_info": it.get("extra_info") or {},
        }
        err = None
        score = 0.0
        try:
            p = subprocess.run(
                ["prlimit", "--as=12884901888", "--cpu=40", "--", "/usr/local/bin/python3", "/opt/guru/verifier_worker.py"],
                input=json.dumps(req),
                text=True,
                capture_output=True,
                timeout=60,
                env=env,
            )
            if p.returncode != 0:
                err = f"rc={p.returncode}: {(p.stderr or '')[:200]}"
            else:
                lines = [ln for ln in p.stdout.strip().splitlines() if ln.strip()]
                payload = json.loads(lines[-1])
                score = float(payload["score"])
                if payload.get("error"):
                    err = str(payload["error"])
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
        out.append({"index": it["index"], "sample_idx": it["sample_idx"], "score": score, "error": err})
    return out


# ---------------------------------------------------------------------------
# 4. Aggregate & Score One (method, benchmark) + Log to W&B
# ---------------------------------------------------------------------------

@app.function(
    image=prep_image,
    cpu=4,
    memory=8192,
    timeout=60 * 60,
    volumes={"/vol": vol},
    secrets=[wandb_secret],
)
def score_and_summarize_benchmark(
    method: str,
    benchmark: str,
    git_sha: str = "",
    vllm_version: str = "0.17.1",
) -> dict[str, Any]:
    """Load generated shards, grade in parallel on gVisor CPU workers, save scored JSONL + summary."""
    vol.reload()
    spec = BENCHMARK_SPECS[benchmark]
    b_dir = Path(f"/vol/evals/unified_16k/{method}/{benchmark}")
    summ_file = b_dir / "summary.json"
    if summ_file.is_file():
        return json.loads(summ_file.read_text())

    data_rows = {
        r["index"]: r
        for r in (json.loads(l) for l in Path(f"/vol/unified_16k_data/{benchmark}.jsonl").read_text().splitlines() if l.strip())
    }
    manifest = json.loads(Path("/vol/unified_16k_data/manifest.json").read_text())

    gen_rows: dict[int, dict[str, Any]] = {}
    for s_idx in range(spec["num_shards"]):
        sf = b_dir / f"shard_{s_idx}_of_{spec['num_shards']}.jsonl"
        assert sf.is_file(), f"Missing generated shard {sf}"
        for l in sf.read_text().splitlines():
            if l.strip():
                rec = json.loads(l)
                gen_rows[rec["index"]] = rec
    assert len(gen_rows) == len(data_rows), f"{method}/{benchmark}: expected {len(data_rows)} rows, got {len(gen_rows)}"

    # Build grading payloads (for LCB, group by problem + zlib-compress tests to stay <<1MB under Modal inline gRPC limit!)
    if spec["kind"] == "lcb":
        prob_items = []
        for idx in sorted(gen_rows.keys()):
            drow = data_rows[idx]
            prob_items.append({
                "index": idx,
                "io_zlib": zlib.compress(drow["input_output_json"].encode("utf-8"), level=6),
                "samples": [
                    {"sample_idx": s["sample_idx"], "code": _extract_python_code(s["completion"])}
                    for s in gen_rows[idx]["samples"]
                ],
            })
        # 1 problem per small batch if its compressed tests are large, else up to 4 problems per batch
        lcb_batches: list[list[dict[str, Any]]] = []
        cur_batch: list[dict[str, Any]] = []
        cur_bytes = 0
        for pi in prob_items:
            sz = len(pi["io_zlib"]) + sum(len(x["code"]) for x in pi["samples"])
            if cur_batch and (len(cur_batch) >= 4 or cur_bytes + sz > 500_000):
                lcb_batches.append(cur_batch)
                cur_batch = []
                cur_bytes = 0
            cur_batch.append(pi)
            cur_bytes += sz
        if cur_batch:
            lcb_batches.append(cur_batch)
        chunk_out = list(score_lcb_chunk.map(lcb_batches))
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
        n_chunks = min(len(payloads), 32 if spec["kind"] == "guru" else (4 if spec["kind"] == "gpqa" else 16))
        chunks = [payloads[i::n_chunks] for i in range(n_chunks)]
        if spec["kind"] == "math":
            chunk_out = list(score_math_chunk.map(chunks))
        elif spec["kind"] == "gpqa":
            chunk_out = list(score_gpqa_chunk.map(chunks))
        else:
            chunk_out = list(score_guru_chunk_u16k.map(chunks))

    score_map: dict[tuple[int, int], tuple[float, str | None]] = {}
    for c_res in chunk_out:
        for r in c_res:
            score_map[(r["index"], r["sample_idx"])] = (float(r["score"]), r["error"])

    # Aggregate per-problem avg@k, pass@1, truncation, loops, length, finished-only acc
    per_problem = []
    all_exact = []
    all_rewards = []
    all_trunc = []
    all_loops = []
    all_lens = []
    fin_exact = []
    err_count = 0
    domain_buckets: dict[str, list[float]] = {}

    for idx in sorted(gen_rows.keys()):
        rec = gen_rows[idx]
        p_exacts = []
        p_rews = []
        for s in rec["samples"]:
            sc, err = score_map[(idx, s["sample_idx"])]
            ex = 1.0 if sc >= 1.0 - 1e-6 else 0.0
            s["reward"] = sc
            s["exact"] = ex
            s["error"] = err
            if err is not None:
                err_count += 1
            p_exacts.append(ex)
            p_rews.append(sc)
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

    scored_file = b_dir / "scored.jsonl"
    with scored_file.open("w", encoding="utf-8") as f:
        for pp in per_problem:
            f.write(json.dumps(pp, ensure_ascii=False) + "\n")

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
            "vllm_version": vllm_version,
            "temperature": UNIFIED_TEMP,
            "top_p": UNIFIED_TOP_P,
            "top_k": UNIFIED_TOP_K,
            "max_tokens": UNIFIED_MAX_TOKENS,
            "benchmark_ids_sha256": manifest["hashes"].get(benchmark),
        },
    }
    summ_file.write_text(json.dumps(summary, indent=2))
    vol.commit()
    pk_str = "/".join(f"@{k}={v:.1f}%" for k, v in ((int(kk.split("@")[1]), vv) for kk, vv in pass_at_k.items()))
    print(
        f"[SCORED {method}/{benchmark}] avg@{spec['n_samples']}={summary['avg_at_k_exact']:.2f}% "
        f"(pass[{pk_str}], fin={summary['non_trunc_exact']:.1f}%, "
        f"trunc={summary['truncation_rate']:.1f}%, len={summary['mean_tokens']:.0f}, err={err_count})",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# 5. Detached Cloud Orchestrator (survives laptop sleep!)
# ---------------------------------------------------------------------------

@app.function(
    image=prep_image,
    cpu=2,
    memory=4096,
    timeout=60 * 60 * 6,
    volumes={"/vol": vol},
    secrets=[wandb_secret],
)
def run_unified_16k_remote(
    preset: str = "core8",
    benchmarks_csv: str = "aime_24,aime_25,aime_26,olympiad_math,lcb_v6,guru_193_s4",
    pairs_csv: str = "",
    git_sha: str = "",
) -> dict[str, Any]:
    """Cloud orchestrator: preps datasets, fans out missing B200 shards in parallel, grades & logs to W&B."""
    import wandb

    t0 = time.monotonic()
    manifest = prepare_unified_datasets.remote()
    print("=== [Unified 16k] Dataset Manifest ===", json.dumps(manifest, indent=2), flush=True)

    ckpt_map = {m: (a, s) for m, a, s in ALL11_CHECKPOINTS}
    target_pairs: list[tuple[str, str]] = []
    if pairs_csv.strip():
        for tok in pairs_csv.split(","):
            tok = tok.strip()
            if not tok:
                continue
            m_name, bname = [x.strip() for x in tok.split(":", 1)]
            assert m_name in ckpt_map, f"Unknown checkpoint {m_name}"
            assert bname in BENCHMARK_SPECS, f"Unknown benchmark {bname}"
            target_pairs.append((m_name, bname))
        benches = sorted({b for _, b in target_pairs})
        ckpts = [(m, ckpt_map[m][0], ckpt_map[m][1]) for m in dict.fromkeys(m for m, _ in target_pairs)]
    else:
        benches = [b.strip() for b in benchmarks_csv.split(",") if b.strip()]
        ckpts = ALL11_CHECKPOINTS if preset == "all11" else CORE8_CHECKPOINTS
        for m_name, _, _ in ckpts:
            for bname in benches:
                target_pairs.append((m_name, bname))

    # Spawn ALL missing B200 generation shards across target (checkpoint, benchmark) pairs in parallel!
    vol.reload()
    gen_handles: dict[tuple[str, str], list[Any]] = {}
    spawned_shards = 0
    skipped_shards = 0
    for m_name, bname in target_pairs:
        a_path, _seed = ckpt_map[m_name]
        spec = BENCHMARK_SPECS[bname]
        hs: list[Any] = []
        for si in range(spec["num_shards"]):
            sf = Path(f"/vol/evals/unified_16k/{m_name}/{bname}/shard_{si}_of_{spec['num_shards']}.jsonl")
            if sf.is_file() and sf.stat().st_size > 0:
                skipped_shards += 1
                continue
            hs.append(
                generate_benchmark_shard.spawn(
                    method=m_name,
                    adapter_rel_path=a_path,
                    benchmark=bname,
                    shard_idx=si,
                    num_shards=spec["num_shards"],
                    n_samples=spec["n_samples"],
                )
            )
            spawned_shards += 1
        gen_handles[(m_name, bname)] = hs

    print(
        f"=== [Unified 16k] Spawned {spawned_shards} B200 shard jobs (skipped {skipped_shards} cached shards) "
        f"across {len(target_pairs)} (ckpt, bench) pairs ===",
        flush=True,
    )

    # Wait per (checkpoint, benchmark) and immediately kick off CPU grading!
    score_handles: dict[tuple[str, str], Any] = {}
    for (m_name, bname), hs in gen_handles.items():
        shard_infos = [h.get() for h in hs]
        vllm_ver = shard_infos[0].get("vllm_version", "0.17.1") if shard_infos else "0.17.1"
        score_handles[(m_name, bname)] = score_and_summarize_benchmark.spawn(
            method=m_name,
            benchmark=bname,
            git_sha=git_sha,
            vllm_version=vllm_ver,
        )

    results: dict[str, dict[str, Any]] = {}
    for m_name, a_path, arm_seed in ckpts:
        m_res: dict[str, Any] = {}
        for pm, pb in target_pairs:
            if pm == m_name:
                m_res[pb] = score_handles[(pm, pb)].get()
        results[m_name] = m_res

        # Log one clean W&B eval run per checkpoint
        run = wandb.init(
            project=WANDB_PROJECT,
            name=f"unified16k-{m_name}",
            group="unified-16k-eval",
            job_type="unified-16k-eval",
            tags=[m_name, f"seed-{arm_seed}", "unified-16k", "qwen3-4b"],
            config={
                "method": m_name,
                "adapter_rel_path": a_path,
                "seed": arm_seed,
                "git_sha": git_sha,
                "temperature": UNIFIED_TEMP,
                "top_p": UNIFIED_TOP_P,
                "top_k": UNIFIED_TOP_K,
                "max_tokens": UNIFIED_MAX_TOKENS,
            },
        )
        log_dict: dict[str, Any] = {}
        for bname, s in m_res.items():
            log_dict[f"u16k/{bname}_avg_exact"] = s["avg_at_k_exact"]
            log_dict[f"u16k/{bname}_pass_any"] = s["pass_at_k_any"]
            for pk_k, pk_v in (s.get("pass_at_k") or {}).items():
                log_dict[f"u16k/{bname}_{pk_k.replace('@', '_at_')}"] = pk_v
            log_dict[f"u16k/{bname}_non_trunc_exact"] = s["non_trunc_exact"]
            log_dict[f"u16k/{bname}_trunc_rate"] = s["truncation_rate"]
            log_dict[f"u16k/{bname}_loop_rate"] = s["loop_rate"]
            log_dict[f"u16k/{bname}_mean_tokens"] = s["mean_tokens"]
            log_dict[f"u16k/{bname}_errors"] = s["errors"]
            for dom, dval in (s.get("domains") or {}).items():
                log_dict[f"u16k/{bname}_dom_{dom}"] = dval
        if all(b in m_res for b in ("aime_24", "aime_25", "aime_26")):
            log_dict["u16k/aime_3yr_avg"] = round(
                (m_res["aime_24"]["avg_at_k_exact"] + m_res["aime_25"]["avg_at_k_exact"] + m_res["aime_26"]["avg_at_k_exact"]) / 3.0,
                2,
            )
        wandb.log(log_dict)
        run.finish()

    vol.reload()
    out_summary_file = Path(f"/vol/evals/unified_16k/suite_summary_{preset}_{int(time.time())}.json")
    out_summary_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "preset": preset,
        "benchmarks": benches,
        "manifest": manifest,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "results": results,
    }
    out_summary_file.write_text(json.dumps(payload, indent=2))
    # Also write latest pointer for easy download
    (out_summary_file.parent / f"latest_{preset}_summary.json").write_text(json.dumps(payload, indent=2))
    vol.commit()
    print(f"\n=== ALL UNIFIED 16K EVALS COMPLETE ({time.monotonic() - t0:.0f}s) ===", flush=True)
    print(f"Saved summary to {out_summary_file}", flush=True)
    return payload


@app.function(
    image=prep_image,
    cpu=2,
    memory=4096,
    timeout=60 * 60,
    volumes={"/vol": vol},
    secrets=[wandb_secret],
)
def score_cached_unified_16k_remote(git_sha: str = "") -> dict[str, Any]:
    """CPU-only ($0 GPU): grade every (checkpoint, benchmark) whose generated shards are already cached on /vol."""
    import wandb

    vol.reload()
    t0 = time.monotonic()
    root = Path("/vol/evals/unified_16k")
    ready_pairs: list[tuple[str, str, int]] = []
    missing_pairs: list[tuple[str, str, int, int]] = []
    ckpt_seed = {m: s for m, _, s in ALL11_CHECKPOINTS}
    ckpt_path = {m: p for m, p, _ in ALL11_CHECKPOINTS}

    for m_name, _, arm_seed in ALL11_CHECKPOINTS:
        for bname, spec in BENCHMARK_SPECS.items():
            b_dir = root / m_name / bname
            present = sum(
                1
                for si in range(spec["num_shards"])
                if (b_dir / f"shard_{si}_of_{spec['num_shards']}.jsonl").is_file()
                and (b_dir / f"shard_{si}_of_{spec['num_shards']}.jsonl").stat().st_size > 0
            )
            if present == spec["num_shards"]:
                ready_pairs.append((m_name, bname, arm_seed))
            elif present > 0:
                missing_pairs.append((m_name, bname, present, spec["num_shards"]))

    print(f"=== [score_cached CPU-ONLY] Ready pairs: {len(ready_pairs)}, Partial (skipped): {missing_pairs} ===", flush=True)
    handles = {
        (m, b): score_and_summarize_benchmark.spawn(method=m, benchmark=b, git_sha=git_sha, vllm_version="0.17.1")
        for m, b, _ in ready_pairs
    }

    results: dict[str, dict[str, Any]] = {}
    for (m, b), h in handles.items():
        results.setdefault(m, {})[b] = h.get()

    for m_name, m_res in results.items():
        run = wandb.init(
            project=WANDB_PROJECT,
            name=f"unified16k-{m_name}",
            group="unified-16k-eval",
            job_type="unified-16k-eval",
            tags=[m_name, f"seed-{ckpt_seed.get(m_name, 42)}", "unified-16k", "qwen3-4b"],
            config={
                "method": m_name,
                "adapter_rel_path": ckpt_path.get(m_name),
                "seed": ckpt_seed.get(m_name, 42),
                "git_sha": git_sha,
                "temperature": UNIFIED_TEMP,
                "top_p": UNIFIED_TOP_P,
                "top_k": UNIFIED_TOP_K,
                "max_tokens": UNIFIED_MAX_TOKENS,
            },
        )
        log_dict: dict[str, Any] = {}
        for bname, s in m_res.items():
            log_dict[f"u16k/{bname}_avg_exact"] = s["avg_at_k_exact"]
            log_dict[f"u16k/{bname}_pass_any"] = s["pass_at_k_any"]
            for pk_k, pk_v in (s.get("pass_at_k") or {}).items():
                log_dict[f"u16k/{bname}_{pk_k.replace('@', '_at_')}"] = pk_v
            log_dict[f"u16k/{bname}_non_trunc_exact"] = s["non_trunc_exact"]
            log_dict[f"u16k/{bname}_trunc_rate"] = s["truncation_rate"]
            log_dict[f"u16k/{bname}_loop_rate"] = s["loop_rate"]
            log_dict[f"u16k/{bname}_mean_tokens"] = s["mean_tokens"]
            log_dict[f"u16k/{bname}_errors"] = s["errors"]
        if all(b in m_res for b in ("aime_24", "aime_25", "aime_26")):
            log_dict["u16k/aime_3yr_avg"] = round(
                (m_res["aime_24"]["avg_at_k_exact"] + m_res["aime_25"]["avg_at_k_exact"] + m_res["aime_26"]["avg_at_k_exact"]) / 3.0,
                2,
            )
        wandb.log(log_dict)
        run.finish()

    vol.reload()
    out_file = root / "cached_summary.json"
    payload = {
        "elapsed_s": round(time.monotonic() - t0, 1),
        "ready_count": len(ready_pairs),
        "partial_skipped": missing_pairs,
        "results": results,
    }
    out_file.write_text(json.dumps(payload, indent=2))
    vol.commit()
    print(f"Saved CPU-only cached summary to {out_file} in {time.monotonic() - t0:.1f}s", flush=True)
    return payload


@app.local_entrypoint()
def main(
    mode: str = "run",
    preset: str = "all11",
    benchmarks: str = "aime_24,aime_25,aime_26,olympiad_math,lcb_v6,guru_193_s4",
    pairs: str = "",
    lcb_min_date: str = "2024-10-01",
    force_rebuild: bool = False,
) -> None:
    git_sha = ""
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    except Exception:
        pass

    if mode == "prep":
        manifest = prepare_unified_datasets.remote(lcb_min_date=lcb_min_date, force_rebuild=force_rebuild)
        print("\n=== UNIFIED 16K DATASET MANIFEST ===", json.dumps(manifest, indent=2), flush=True)
        return

    if mode == "score_cached":
        out = score_cached_unified_16k_remote.remote(git_sha=git_sha)
        print("\n=== UNIFIED 16K CACHED SUMMARY (CPU-ONLY, $0 GPU) ===", flush=True)
        for m_name, m_res in out["results"].items():
            row_str = " | ".join(f"{b}={s['avg_at_k_exact']:.2f}% (t={s['truncation_rate']:.0f}%)" for b, s in sorted(m_res.items()))
            print(f"  {m_name:<36} | {row_str}", flush=True)
        return

    out = run_unified_16k_remote.remote(preset=preset, benchmarks_csv=benchmarks, pairs_csv=pairs, git_sha=git_sha)
    print("\n=== UNIFIED 16K SUMMARY ===", flush=True)
    for m_name, m_res in out["results"].items():
        row_str = " | ".join(f"{b}={s['avg_at_k_exact']:.2f}% (t={s['truncation_rate']:.0f}%)" for b, s in m_res.items())
        print(f"  {m_name:<36} | {row_str}", flush=True)
