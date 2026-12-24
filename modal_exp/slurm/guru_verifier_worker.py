"""Execute pinned GURU reward dispatcher resolving guru_experiment/reference/verl dynamically."""
import json
import sys
import types
from pathlib import Path

GURU_DIR = Path(__file__).resolve().parents[2] / "guru_experiment"
for name, path in [
    ("verl", str(GURU_DIR / "reference" / "verl")),
    ("verl.utils", str(GURU_DIR / "reference" / "verl" / "utils")),
]:
    m = types.ModuleType(name)
    m.__path__ = [path]
    sys.modules[name] = m

from verl.utils.reward_score import default_compute_score  # noqa: E402

request = json.load(sys.stdin)
score = default_compute_score(
    request["data_source"],
    request["solution"],
    request["ground_truth"],
    request.get("extra_info") or {},
)
score = score["score"] if isinstance(score, dict) else score
if not isinstance(score, (bool, int, float)):
    raise ValueError("Unsupported reward type")
print(json.dumps({"score": float(score)}))
