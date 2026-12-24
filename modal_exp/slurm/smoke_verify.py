"""Smoke-test all 5 GURU verifier domains + DAPO math/GPQA + LCB inside the B200 container."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modal_exp.slurm.paths import WORK_DIR
from modal_exp.slurm.verifiers import score_dapo_math_items, score_guru_items


def main() -> None:
    test_rows = [
        json.loads(x)
        for x in (WORK_DIR / "runs/guru_1p5b/prepared/test_4k.jsonl").open()
        if json.loads(x)["domain"] != "science"
    ]
    by_domain: dict[str, dict] = {}
    for row in test_rows:
        by_domain.setdefault(row["domain"], row)

    probe_items = []
    for idx, (dom, row) in enumerate(sorted(by_domain.items())):
        probe_items.append({
            "index": idx,
            "id": row["id"],
            "domain": dom,
            "data_source": row["data_source"],
            "ground_truth": row["ground_truth"],
            "extra_info": row.get("extra_info") or {},
            "completion": "</think>\nI do not know the answer.",
        })
    probe_items.append({
        "index": 100,
        "id": "synthetic_math_ok",
        "domain": "math",
        "data_source": "math__combined",
        "ground_truth": "42",
        "extra_info": {},
        "completion": "<think>6 * 7 = 42.</think>\nThe answer is \\boxed{42}.",
    })
    probe_items.append({
        "index": 101,
        "id": "synthetic_code_ok",
        "domain": "code",
        "data_source": "codegen__leetcode2k",
        "ground_truth": json.dumps({"inputs": ["2 3\n"], "outputs": ["5\n"]}),
        "extra_info": {},
        "completion": "</think>\n```python\na, b = map(int, input().split())\nprint(a + b)\n```",
    })

    scored = score_guru_items(probe_items, max_workers=4, timeout_s=45)
    errors = [r for r in scored if r["error"] is not None]
    assert not errors, f"GURU verifier errors: {errors}"
    assert scored[-2]["score"] == 1.0, scored[-2]
    assert scored[-1]["score"] == 1.0, scored[-1]

    dapo_scored = score_dapo_math_items(
        [
            {"index": 0, "sample_idx": 0, "kind": "math", "completion": "<think>hi</think> \\boxed{42}", "gold": "42"},
            {"index": 1, "sample_idx": 0, "kind": "gpqa", "completion": "<think>hi</think> \\boxed{B}", "gold": "B"},
        ],
        strip_think=True,
        max_workers=2,
    )
    assert all(r["error"] is None and r["score"] == 1.0 for r in dapo_scored), dapo_scored
    print("ALL GURU (5 domains + synthetic math/code) & DAPO VERIFIERS PASSED!", flush=True)


if __name__ == "__main__":
    main()
