"""CPU-only local asset preparation for GURU, Unified 16k (7 benchmarks), and DAPO-Math-17K.

Runs cleanly on cpu-workers (no Modal, no W&B, no GPU needed).
Reuses exact pinned snapshots from `/scratch/shared/hf_home/hub` when present,
and downloads remaining public datasets/EAGLE-3 into `$MLC_PPO_DATA_ROOT/hf_cache`
with `HF_TOKEN=""` so Sarvam credentials are never touched.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import pickle
import random
import re
import subprocess
import sys
import unicodedata
import zlib
from pathlib import Path
from typing import Any

# Ensure repo root on sys.path
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modal_exp.common import GURU_DATASET, GURU_REV
from modal_exp.slurm.models import MODEL_SPECS, QWEN3_EAGLE3_MODEL, get_model_spec
from modal_exp.slurm.paths import (
    DAPO_DATA_DIR,
    DATA_ROOT,
    HF_CACHE_DIR,
    MODELS_DIR,
    POISE_DATA_DIR,
    U16K_DATA_DIR,
    WORK_DIR,
    atomic_write_json,
)

DAPO_DATASET = "BytedTsinghua-SIA/DAPO-Math-17k"
DAPO_DATASET_REV = "65877096c24ffa7abc4e4fa5edb95cf3413a5674"
SHARED_HF_HUB = Path("/scratch/shared/hf_home/hub")


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s.lower())).strip()


def _word_ngrams(s: str, n: int = 13) -> set[str]:
    words = _norm_text(s).split()
    if len(words) < n:
        return {_norm_text(s)} if words else set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def _norm_problem(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s).strip()).casefold()


def _strip_dapo_wrapper(s: str) -> str:
    prefix = (
        "Solve the following math problem step by step. "
        "The last line of your response should be of the form Answer: $Answer (without quotes) "
        "where $Answer is the answer to the problem.\n\n"
    )
    text = s[len(prefix) :].strip() if s.startswith(prefix) else s.strip()
    return re.sub(r'\s*Remember to put your answer on its own line after "Answer:"\.\s*$', "", text).strip()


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


def _model_snapshot_complete(target: Path) -> bool:
    """Verify config AND all safetensors weight shards exist (catches interrupted downloads)."""
    if not (target / "config.json").is_file():
        return False
    idx = target / "model.safetensors.index.json"
    if idx.is_file():
        try:
            wmap = json.loads(idx.read_text()).get("weight_map", {})
            return bool(wmap) and all((target / fn).is_file() for fn in set(wmap.values()))
        except Exception:
            return False
    return any(target.glob("*.safetensors"))


def prep_models(model_keys: list[str] | None = None) -> dict[str, str]:
    from huggingface_hub import snapshot_download

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    keys = model_keys or ["qwen3_4b"]
    ready: dict[str, str] = {}
    for mk in keys:
        spec = get_model_spec(mk)
        target = spec.local_dir
        shared_snap = SHARED_HF_HUB / spec.shared_hub_dirname / "snapshots" / spec.revision
        if not _model_snapshot_complete(target):
            if _model_snapshot_complete(shared_snap):
                if target.is_symlink():
                    target.unlink()
                target.symlink_to(shared_snap)
                print(f"[models] Symlinked shared {shared_snap} -> {target}", flush=True)
            else:
                print(f"[models] Downloading {spec.hf_repo}@{spec.revision[:12]} -> {target}...", flush=True)
                snapshot_download(spec.hf_repo, revision=spec.revision, local_dir=str(target))
                assert _model_snapshot_complete(target), f"Incomplete download in {target}"
        else:
            print(f"[models] Ready: {target}", flush=True)
        ready[mk] = str(target)

        if mk == "qwen3_4b":
            eagle_target = MODELS_DIR / "qwen3_4b_eagle3"
            if not _model_snapshot_complete(eagle_target):
                print(f"[models] Downloading {QWEN3_EAGLE3_MODEL} -> {eagle_target}...", flush=True)
                snapshot_download(QWEN3_EAGLE3_MODEL, local_dir=str(eagle_target))
            else:
                print(f"[models] Ready: {eagle_target}", flush=True)
            ready["eagle3"] = str(eagle_target)

    return ready


def prep_guru_splits() -> dict[str, Any]:
    from huggingface_hub import hf_hub_download

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    link = WORK_DIR / "guru_experiment"
    if link.is_symlink():
        link.unlink()
    if not link.exists():
        link.symlink_to(REPO_ROOT / "guru_experiment")

    train_out = WORK_DIR / "runs/guru_4b/train_noscience.jsonl"
    test_out = WORK_DIR / "runs/guru_1p5b/prepared/test_4k.jsonl"
    val_out = WORK_DIR / "runs/guru_1p5b/prepared/validation_4k.jsonl"

    if not (train_out.is_file() and test_out.is_file() and val_out.is_file()):
        print("[guru] Running guru_experiment/prepare.py ...", flush=True)
        subprocess.run([sys.executable, str(REPO_ROOT / "guru_experiment/prepare.py")], cwd=WORK_DIR, check=True)
        print("[guru] Running guru_experiment/select_splits.py ...", flush=True)
        subprocess.run([sys.executable, str(REPO_ROOT / "guru_experiment/select_splits.py")], cwd=WORK_DIR, check=True)
    else:
        print("[guru] Reusing existing verified GURU splits.", flush=True)

    train_rows = [json.loads(x) for x in train_out.open()]
    test_all = [json.loads(x) for x in test_out.open()]
    test_noscience = [r for r in test_all if r["domain"] != "science"]
    val_rows = [json.loads(x) for x in val_out.open()]

    assert len(train_rows) == 1448, f"Expected 1448 train rows, got {len(train_rows)}"
    assert len(test_noscience) == 193, f"Expected 193 non-science test rows, got {len(test_noscience)}"

    # Download GPQA Diamond 198 parquet from pinned GURU repo (exact match to eval_unified_16k.py)
    POISE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    gpqa_target = POISE_DATA_DIR / "stem__gpqa_diamond_198.parquet"
    if not gpqa_target.is_file():
        print("[guru] Downloading offline_eval/stem__gpqa_diamond_198.parquet ...", flush=True)
        dl = hf_hub_download(
            GURU_DATASET,
            filename="offline_eval/stem__gpqa_diamond_198.parquet",
            repo_type="dataset",
            revision=GURU_REV,
        )
        gpqa_target.write_bytes(Path(dl).read_bytes())

    summary = {
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "test_noscience_count": len(test_noscience),
        "train_ids_sha256": hashlib.sha256("\n".join(sorted(r["id"] for r in train_rows)).encode()).hexdigest()[:16],
        "test_ids_sha256": hashlib.sha256("\n".join(sorted(r["id"] for r in test_noscience)).encode()).hexdigest()[:16],
        "gpqa_parquet": str(gpqa_target),
    }
    print("[guru] Summary:", json.dumps(summary, indent=2), flush=True)
    return summary


def prep_unified_16k(lcb_min_date: str = "2024-10-01", force_rebuild: bool = False) -> dict[str, Any]:
    import pyarrow.parquet as pq
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    U16K_DATA_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = U16K_DATA_DIR / "manifest.json"
    benches = ("aime_24", "aime_25", "aime_26", "olympiad_math", "lcb_v6", "guru_193_s4", "gpqa_diamond")
    if meta_path.is_file() and not force_rebuild and all((U16K_DATA_DIR / f"{b}.jsonl").is_file() for b in benches):
        meta = json.loads(meta_path.read_text())
        print("[u16k] Using cached manifest:", json.dumps(meta["counts"]), flush=True)
        return meta

    train_path = WORK_DIR / "runs/guru_4b/train_noscience.jsonl"
    assert train_path.is_file(), f"Missing {train_path}"
    guru_train_norm: set[str] = set()
    guru_train_ngrams: set[str] = set()
    with train_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            p_txt = (
                " ".join(str(m.get("content", "")) for m in row["prompt"])
                if isinstance(row.get("prompt"), list)
                else str(row.get("prompt", ""))
            )
            guru_train_norm.add(_norm_text(p_txt))
            guru_train_ngrams.update(_word_ngrams(p_txt, 13))
    print(f"[u16k] Indexed {len(guru_train_norm)} GURU train prompts ({len(guru_train_ngrams):,} 13-grams)", flush=True)

    def _is_contaminated(text: str) -> bool:
        nt = _norm_text(text)
        if nt in guru_train_norm:
            return True
        ngs = _word_ngrams(text, 13)
        if not ngs:
            return False
        return (sum(1 for g in ngs if g in guru_train_ngrams) / len(ngs)) >= 0.30

    MATH_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
    manifest: dict[str, Any] = {"counts": {}, "hashes": {}, "dedup_dropped": {}, "lcb_min_date": lcb_min_date}

    def _save_bench(name: str, items: list[dict[str, Any]]) -> None:
        p = U16K_DATA_DIR / f"{name}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for idx, it in enumerate(items):
                it["index"] = idx
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        h = hashlib.sha256("\n".join(str(it["id"]) for it in items).encode()).hexdigest()[:16]
        manifest["counts"][name] = len(items)
        manifest["hashes"][name] = h
        print(f"[u16k] Saved {name}: n={len(items)} sha={h}", flush=True)

    # 1. AIME '24
    ds24 = load_dataset("HuggingFaceH4/aime_2024", split="train")
    _save_bench(
        "aime_24",
        [
            {
                "id": f"aime24_{row.get('id', i)}",
                "messages": [{"role": "user", "content": str(row["problem"]).strip() + MATH_SUFFIX}],
                "gold_answers": [str(row["answer"]).strip()],
                "is_aime": True,
            }
            for i, row in enumerate(ds24)
        ],
    )

    # 2. AIME '25
    ds25 = load_dataset("math-ai/aime25", split="test")
    _save_bench(
        "aime_25",
        [
            {
                "id": f"aime25_{row.get('id', i)}",
                "messages": [{"role": "user", "content": str(row["problem"]).strip() + MATH_SUFFIX}],
                "gold_answers": [str(row["answer"]).strip()],
                "is_aime": True,
            }
            for i, row in enumerate(ds25)
        ],
    )

    # 3. AIME '26
    ds26_dict = load_dataset("MathArena/aime_2026")
    split26 = "train" if "train" in ds26_dict else next(iter(ds26_dict.keys()))
    ds26 = ds26_dict[split26]
    items26 = []
    for i, row in enumerate(ds26):
        prob = str(row.get("problem") or row.get("question") or "").strip()
        ans = str(row.get("answer") or row.get("final_answer") or "").strip()
        assert prob and ans, f"Unexpected MathArena/aime_2026 schema: {list(row.keys())}"
        items26.append(
            {
                "id": f"aime26_{row.get('problem_idx', row.get('id', i))}",
                "messages": [{"role": "user", "content": prob + MATH_SUFFIX}],
                "gold_answers": [ans],
                "is_aime": True,
            }
        )
    _save_bench("aime_26", items26)

    # 4. OlympiadBench (OE_TO_maths_en_COMP)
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
        items_oly.append(
            {
                "id": f"olympiad_{row.get('id', i)}",
                "messages": [{"role": "user", "content": q + MATH_SUFFIX}],
                "gold_answers": golds,
                "is_aime": False,
            }
        )
    manifest["dedup_dropped"]["olympiad_math"] = oly_dropped
    _save_bench("olympiad_math", items_oly)

    # 5. LiveCodeBench v6
    lcb_files = ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"]
    raw_lcb_rows = []
    for lf in lcb_files:
        p_local = hf_hub_download(repo_id="livecodebench/code_generation_lite", filename=lf, repo_type="dataset")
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
        in_out: dict[str, Any] = {
            "inputs": [t["input"] for t in all_tests],
            "outputs": [t["output"] for t in all_tests],
        }
        if fn_name:
            in_out["fn_name"] = fn_name
        items_lcb.append(
            {
                "id": f"lcb_{qid}",
                "contest_date": cdate,
                "difficulty": row.get("difficulty", ""),
                "platform": row.get("platform", ""),
                "messages": [{"role": "user", "content": _build_lcb_prompt(row)}],
                "input_output_json": json.dumps(in_out),
            }
        )
    manifest["dedup_dropped"]["lcb_v6"] = lcb_dropped
    _save_bench("lcb_v6", items_lcb)

    # 6. GURU-193 (non-science)
    guru_path = WORK_DIR / "runs/guru_1p5b/prepared/test_4k.jsonl"
    items_guru = []
    with guru_path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            if str(row.get("domain", "")).lower() == "science":
                continue
            p_raw = row["prompt"]
            msgs = p_raw if isinstance(p_raw, list) else [{"role": "user", "content": str(p_raw)}]
            items_guru.append(
                {
                    "id": str(row.get("id", f"guru_{i}")),
                    "domain": row["domain"],
                    "data_source": row["data_source"],
                    "messages": msgs,
                    "ground_truth": row["ground_truth"],
                    "extra_info": row.get("extra_info") or {},
                }
            )
    assert len(items_guru) == 193, f"Expected 193 GURU rows, got {len(items_guru)}"
    _save_bench("guru_193_s4", items_guru)

    # 7. GPQA Diamond (198)
    gpqa_pq = POISE_DATA_DIR / "stem__gpqa_diamond_198.parquet"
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
        if _is_contaminated(q_txt):
            gpqa_dropped += 1
            continue
        rm = row.get("reward_model") or {}
        gt = rm.get("ground_truth") if isinstance(rm, dict) else row.get("ground_truth")
        assert gt is not None and str(gt).strip(), f"Missing GPQA ground_truth on row {i}"
        items_gpqa.append(
            {
                "id": f"gpqa_{i}",
                "data_source": str(row.get("data_source", "stem__gpqa_diamond")),
                "messages": msgs,
                "gold_answer": str(gt).strip().upper(),
                "extra_info": row.get("extra_info") or {},
            }
        )
    assert len(items_gpqa) == 198, f"Expected 198 GPQA Diamond rows, got {len(items_gpqa)}"
    manifest["dedup_dropped"]["gpqa_diamond"] = gpqa_dropped
    _save_bench("gpqa_diamond", items_gpqa)

    atomic_write_json(meta_path, manifest)
    return manifest


def prep_dapo(force_rebuild: bool = False) -> dict[str, Any]:
    import pyarrow.parquet as pq
    from datasets import load_dataset
    from math_verify import parse, verify

    DAPO_DATA_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = DAPO_DATA_DIR / "manifest.json"
    needed = ("train.jsonl", "dapo_val.jsonl", "dapo_test.jsonl", "math500.jsonl", "aime24.jsonl", "aime25.jsonl", "aime26.jsonl")
    if manifest_path.is_file() and not force_rebuild and all((DAPO_DATA_DIR / f).is_file() for f in needed):
        meta = json.loads(manifest_path.read_text())
        print("[dapo] Using cached manifest:", json.dumps(meta["counts"]), flush=True)
        return meta

    def _valid_gold(g: Any) -> bool:
        return bool(isinstance(g, str) and g.strip() and parse(g, extraction_mode="first_match", fallback_mode="no_fallback"))

    def _get_field(r: dict[str, Any], keys: tuple[str, ...]) -> str:
        for k in keys:
            val = r.get(k)
            if val is not None and str(val).strip():
                return str(val).strip()
        raise ValueError(f"Missing fields {keys} in {list(r.keys())}")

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
            norm_set.add(_norm_problem(prob))
            items.append({"index": i, "id": f"{bname}_{row.get('id', i)}", "problem": prob, "gold": ans})
        bench_rows[bname] = items
        bench_norm_sets[bname] = norm_set

    # Prefer reading pinned DAPO-Math-17k parquet directly from shared HF hub snapshot if available!
    shared_dapo_snap = SHARED_HF_HUB / "datasets--BytedTsinghua-SIA--DAPO-Math-17k" / "snapshots" / DAPO_DATASET_REV
    parquet_files = sorted(shared_dapo_snap.rglob("*.parquet")) if shared_dapo_snap.is_dir() else []
    if parquet_files:
        print(f"[dapo] Reading pinned DAPO-Math-17k directly from shared snapshot ({len(parquet_files)} parquet files)", flush=True)
        def _iter_source():
            for pf in parquet_files:
                pfile = pq.ParquetFile(pf)
                for batch in pfile.iter_batches(batch_size=4096):
                    for row in batch.to_pylist():
                        yield row
        source = _iter_source()
    else:
        print(f"[dapo] Streaming {DAPO_DATASET}@{DAPO_DATASET_REV[:12]} from HF...", flush=True)
        source = load_dataset(DAPO_DATASET, split="train", streaming=True, revision=DAPO_DATASET_REV)

    dedup_targets = ("math500", "aime24", "aime25")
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
        problem = _strip_dapo_wrapper(original)
        key = _norm_problem(problem)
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
        candidates.append(
            {
                "id": hashlib.sha256(key.encode()).hexdigest()[:16],
                "problem": problem,
                "gold": str(gold).strip(),
                "source_index": str((row.get("extra_info") or {}).get("index", "")),
            }
        )

    candidates = [r for r in candidates if _norm_problem(r["problem"]) not in conflicts]
    assert len(candidates) >= 1000, f"Too few DAPO candidates: {len(candidates)}"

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
    atomic_write_json(manifest_path, manifest)
    print("[dapo] Summary:", json.dumps(manifest["counts"], indent=2), flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument(
        "--models",
        default="qwen3_4b",
        help="Comma-separated model keys (qwen3_4b,smollm3_3b,olmo3_7b) or 'all'",
    )
    args = parser.parse_args()

    model_keys = list(MODEL_SPECS.keys()) if args.models.strip() == "all" else [m.strip() for m in args.models.split(",") if m.strip()]

    # Keep all HF downloads strictly local under DATA_ROOT with NO Sarvam token!
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)
    os.environ["HF_HUB_CACHE"] = str(HF_CACHE_DIR / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(HF_CACHE_DIR / "datasets")
    os.environ["HF_TOKEN"] = ""
    os.environ["HF_TOKEN_PATH"] = str(HF_CACHE_DIR / "no_token")
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

    print(f"=== Prep All Assets into {DATA_ROOT} (models={model_keys}) ===", flush=True)
    m_res = prep_models(model_keys=model_keys)
    g_res = prep_guru_splits()
    u_res = prep_unified_16k(force_rebuild=args.force_rebuild)
    d_res = prep_dapo(force_rebuild=args.force_rebuild)
    summary = {"models": m_res, "guru": g_res, "unified_16k": u_res["counts"], "dapo": d_res["counts"]}
    atomic_write_json(DATA_ROOT / "prep_summary.json", summary)
    print("\n=== ALL ASSETS READY ===\n", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
