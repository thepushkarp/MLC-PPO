"""Local parallel CPU verifiers for DAPO math, GPQA, GURU, and LiveCodeBench v6.

Zero Modal dependency. Uses exact pinned grading logic and prlimit sandboxing.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path
from typing import Any

from modal_exp.slurm.paths import LCB_OPT_DIR, REPO_ROOT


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


def extract_python_code(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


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

    pred = _clean(_extract_last_boxed(tail))
    if pred is None:
        matches = re.findall(
            r"(?i)(?:final\s+answer|the\s+correct\s+answer\s+is|the\s+answer\s+is|answer)\s*(?::|is)?\s*\*?\*?\s*\$?(?:\\(?:text|mathrm|mathbf)\{)?\(?([A-D])\)?(?:\})?\$?\*?\*?(?:\b|\)|\.|$)",
            tail,
        )
        if matches:
            pred = matches[-1].upper()
    return (1.0 if pred == gold else 0.0), None


def grade_u16k_math_single(completion: str, gold_answers: list[str], is_aime: bool = False) -> float:
    """Exact Unified 16k math grader matching `modal_exp/eval_unified_16k.py`."""
    from math_verify import parse, verify

    tail = completion.split("</think>")[-1] if "</think>" in completion else completion
    boxed = _extract_last_boxed(tail)
    cand_str = boxed if boxed is not None else tail[-512:]

    if is_aime:
        gold_ints = set()
        for g in gold_answers:
            m = re.search(r"-?\d+", str(g).strip())
            if m:
                gold_ints.add(int(m.group(0)))
        if boxed is not None:
            cleaned = re.sub(r"[,\s\$]", "", boxed)
            if re.fullmatch(r"-?\d+", cleaned):
                return 1.0 if int(cleaned) in gold_ints else 0.0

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


def verify_trl_math_versions() -> None:
    expected = {
        "math-verify": "0.9.0",
        "latex2sympy2-extended": "1.11.0",
        "antlr4-python3-runtime": "4.13.2",
    }
    actual = {k: version(k) for k in expected}
    if actual != expected:
        raise RuntimeError(f"Verifier version mismatch: {actual} != {expected}")


def _score_dapo_chunk_worker(args: tuple[list[dict[str, Any]], bool]) -> list[dict[str, Any]]:
    items, strip_think = args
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


def score_dapo_math_items(
    items: list[dict[str, Any]],
    *,
    strip_think: bool = True,
    max_workers: int = 12,
) -> list[dict[str, Any]]:
    verify_trl_math_versions()
    if not items:
        return []
    workers = min(max_workers, max(1, os.cpu_count() or 1), len(items))
    if workers <= 1:
        return _score_dapo_chunk_worker((items, strip_think))
    chunks = [items[i::workers] for i in range(workers)]
    out: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_score_dapo_chunk_worker, [(c, strip_think) for c in chunks]):
            out.extend(res)
    return out


def _score_u16k_math_chunk_worker(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for it in items:
        sc = grade_u16k_math_single(it["completion"], it["gold_answers"], is_aime=bool(it.get("is_aime")))
        out.append({"index": it["index"], "sample_idx": it["sample_idx"], "score": sc, "error": None})
    return out


def score_u16k_math_items(items: list[dict[str, Any]], *, max_workers: int = 12) -> list[dict[str, Any]]:
    verify_trl_math_versions()
    if not items:
        return []
    workers = min(max_workers, max(1, os.cpu_count() or 1), len(items))
    chunks = [items[i::workers] for i in range(workers)]
    out: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_score_u16k_math_chunk_worker, chunks):
            out.extend(res)
    return out


def score_u16k_gpqa_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for it in items:
        sc, err = grade_gpqa_single(it["completion"], it["gold_answer"])
        out.append({"index": it["index"], "sample_idx": it["sample_idx"], "score": sc, "error": err})
    return out


def _run_guru_single(item: dict[str, Any], guru_dir: Path, py_exe: str, timeout_s: int) -> dict[str, Any]:
    py_bin_dir = str(Path(py_exe).parent)
    with tempfile.TemporaryDirectory(prefix="guru_ver_", dir="/tmp") as tmpd:
        env = {
            "PATH": f"{py_bin_dir}:/usr/local/bin:/usr/bin:/bin",
            "HOME": tmpd,
            "TMPDIR": tmpd,
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "PYTHONPATH": str(guru_dir / "vendor"),
            "CODER1_EXEC": "unsafe_local",
            "CONDA_BIN_PATH": py_bin_dir,
        }
        req = {
            "data_source": item["data_source"],
            "solution": item["completion"],
            "ground_truth": item["ground_truth"],
            "extra_info": item.get("extra_info") or {},
        }
        cmd = [
            "prlimit",
            "--as=12884901888",
            "--cpu=40",
            "--fsize=67108864",
            "--nofile=256",
            "--core=0",
            "--",
            py_exe,
            str(Path(__file__).resolve().parent / "guru_verifier_worker.py"),
        ]
        score = 0.0
        err = None
        try:
            proc = subprocess.run(
                cmd,
                input=json.dumps(req),
                text=True,
                capture_output=True,
                timeout=timeout_s,
                check=False,
                env=env,
                cwd=tmpd,
            )
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-400:]
                if "ModuleNotFoundError" in err or "ImportError" in err:
                    raise RuntimeError(f"Fatal verifier import error: {err}")
            else:
                lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
                payload = json.loads(lines[-1])
                score = float(payload["score"])
                if payload.get("error"):
                    err = str(payload["error"])
        except RuntimeError:
            raise
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"

    out = {"reward": score, "score": score, "error": err}
    if "index" in item:
        out["index"] = item["index"]
    if "sample_idx" in item:
        out["sample_idx"] = item["sample_idx"]
    return out


def score_guru_items(
    items: list[dict[str, Any]],
    *,
    max_workers: int = 12,
    timeout_s: int = 60,
    repo_root: Path = REPO_ROOT,
) -> list[dict[str, Any]]:
    if not items:
        return []
    guru_dir = repo_root / "guru_experiment"
    py_exe = sys.executable
    workers = min(max_workers, max(1, os.cpu_count() or 1), len(items))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_guru_single, it, guru_dir, py_exe, timeout_s) for it in items]
        return [f.result() for f in futs]


_LCB_SUBPROC_CODE = """
import json, sys
sys.path.insert(0, sys.argv[1])
from lcb_runner.evaluation.compute_code_generation_metrics import check_correctness
req = json.loads(sys.stdin.read())
res, _meta = check_correctness({"input_output": req["input_output"]}, req["code"], timeout=6, debug=False)
ok = bool(isinstance(res, list) and len(res) > 0 and all(x is True or x == 1 for x in res))
print(json.dumps({"passed": 1.0 if ok else 0.0}))
"""


def _run_lcb_single(task: tuple[int, int, str, str], py_exe: str) -> dict[str, Any]:
    idx, sample_idx, io_json, code = task
    if not code:
        return {"index": idx, "sample_idx": sample_idx, "score": 0.0, "error": None}
    py_bin_dir = str(Path(py_exe).parent)
    passed = 0.0
    err = None
    with tempfile.TemporaryDirectory(prefix="lcb_ver_", dir="/tmp") as tmpd:
        env = {
            "PATH": f"{py_bin_dir}:/usr/local/bin:/usr/bin:/bin",
            "HOME": tmpd,
            "TMPDIR": tmpd,
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "PYTHONPATH": str(LCB_OPT_DIR),
        }
        try:
            req = json.dumps({"input_output": io_json, "code": code})
            proc = subprocess.run(
                [
                    "prlimit",
                    "--as=2147483648",
                    "--",
                    py_exe,
                    "-c",
                    _LCB_SUBPROC_CODE,
                    str(LCB_OPT_DIR),
                ],
                input=req,
                text=True,
                capture_output=True,
                timeout=25,
                env=env,
                cwd=tmpd,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                payload = json.loads(proc.stdout.strip().splitlines()[-1])
                passed = float(payload.get("passed", 0.0))
            elif proc.returncode != 0:
                passed = 0.0
        except subprocess.TimeoutExpired:
            passed = 0.0
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
    return {"index": idx, "sample_idx": sample_idx, "score": passed, "error": err}


def score_lcb_u16k_items(
    tasks: list[tuple[int, int, str, str]],
    *,
    max_workers: int = 12,
) -> list[dict[str, Any]]:
    if not tasks:
        return []
    py_exe = sys.executable
    workers = min(max_workers, max(1, os.cpu_count() or 1), len(tasks))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_lcb_single, t, py_exe) for t in tasks]
        return [f.result() for f in futs]
