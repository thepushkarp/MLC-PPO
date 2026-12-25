"""Pinned multi-model registry and tokenizer/stop-token helpers for Slurm B200 runs.

Supports exact parity across all three paper families:
  - `qwen3_4b`:   Qwen/Qwen3-4B @ 1cfa9a720891 (36 layers, EAGLE-3, top_k=20)
  - `smollm3_3b`: HuggingFaceTB/SmolLM3-3B @ a07cc9a04f16 (36 layers, n-gram, top_k=-1)
  - `olmo3_7b`:   allenai/Olmo-3-7B-Instruct-DPO @ b33130b7de49 (32 layers, n-gram, top_k=-1)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from modal_exp.common import QWEN3_4B_MODEL, QWEN3_4B_REV
from modal_exp.slurm.paths import MODELS_DIR

SMOLLM3_3B_MODEL = "HuggingFaceTB/SmolLM3-3B"
SMOLLM3_3B_REV = "a07cc9a04f16550a088caea529712d1d335b0ac1"

OLMO3_7B_MODEL = "allenai/Olmo-3-7B-Instruct-DPO"
OLMO3_7B_REV = "b33130b7de49f0c2553b5c2b3bc8409ff3e627d1"

QWEN3_EAGLE3_MODEL = "AngelSlim/Qwen3-4B_eagle3"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_repo: str
    revision: str
    hf_variant_name: str      # Canonical HF folder name under checkpoints/<dataset>/<hf_variant_name>/
    local_dir_name: str       # Folder under MODELS_DIR
    num_layers: int
    poise_layer_0idx: int     # 0-indexed transformer block (~53% depth) for POISE hidden-state pooling
    eval_top_k: int           # 20 for Qwen3, -1 (unrestricted) for SmolLM3 / OLMo3
    eval_max_num_seqs: int    # 256 for 3B/4B, 128 for 7B on 180 GB B200
    spec_method: str          # "eagle3" or "ngram"
    fixed_eos_ids: tuple[int, ...] = ()  # Optional override; empty => resolve dynamically from GenerationConfig

    @property
    def poise_hidden_state_idx(self) -> int:
        # hidden_states[0] is embeddings; hidden_states[i + 1] is output of model.layers[i]
        return self.poise_layer_0idx + 1

    @property
    def local_dir(self) -> Path:
        return MODELS_DIR / self.local_dir_name

    @property
    def shared_hub_dirname(self) -> str:
        return "models--" + self.hf_repo.replace("/", "--")


MODEL_SPECS: dict[str, ModelSpec] = {
    "qwen3_4b": ModelSpec(
        key="qwen3_4b",
        hf_repo=QWEN3_4B_MODEL,
        revision=QWEN3_4B_REV,
        hf_variant_name="qwen3-4b-thinking",
        local_dir_name=f"qwen3_4b_{QWEN3_4B_REV[:12]}",
        num_layers=36,
        poise_layer_0idx=19,  # 19/36 = 52.8% depth (official POISE)
        eval_top_k=20,
        eval_max_num_seqs=256,
        spec_method="eagle3",
        fixed_eos_ids=(151645,),
    ),
    "smollm3_3b": ModelSpec(
        key="smollm3_3b",
        hf_repo=SMOLLM3_3B_MODEL,
        revision=SMOLLM3_3B_REV,
        hf_variant_name="smollm3-3b-thinking",
        local_dir_name=f"smollm3_3b_{SMOLLM3_3B_REV[:12]}",
        num_layers=36,
        poise_layer_0idx=19,  # 19/36 = 52.8% depth
        eval_top_k=-1,
        eval_max_num_seqs=256,
        spec_method="ngram",
    ),
    "olmo3_7b": ModelSpec(
        key="olmo3_7b",
        hf_repo=OLMO3_7B_MODEL,
        revision=OLMO3_7B_REV,
        hf_variant_name="olmo3-7b-thinking",
        local_dir_name=f"olmo3_7b_{OLMO3_7B_REV[:12]}",
        num_layers=32,
        poise_layer_0idx=16,  # 16/32 = 50.0% depth (middle layer)
        eval_top_k=-1,
        eval_max_num_seqs=128,
        spec_method="ngram",
    ),
}


def get_model_spec(model_key: str) -> ModelSpec:
    if model_key not in MODEL_SPECS:
        raise ValueError(f"Unknown --model={model_key!r}; expected one of {sorted(MODEL_SPECS)}")
    return MODEL_SPECS[model_key]


def sanitize_chat_template(template: str | None) -> str | None:
    """Freeze dynamic dates (e.g., SmolLM3 strftime_now) so prompts are 100% deterministic across days."""
    if not template:
        return template
    return re.sub(r"""strftime_now\(['"]%d %B %Y['"]\)""", '"20 November 2026"', template)


def load_model_tokenizer(spec: ModelSpec):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(spec.local_dir), use_fast=True, trust_remote_code=True)
    if getattr(tok, "chat_template", None):
        tok.chat_template = sanitize_chat_template(tok.chat_template)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def resolve_stop_token_ids(spec: ModelSpec, tokenizer) -> list[int]:
    """Return deduplicated EOS/stop token IDs matching GenerationConfig + tokenizer.eos_token_id."""
    if spec.fixed_eos_ids:
        return list(spec.fixed_eos_ids)
    from transformers import AutoConfig, GenerationConfig

    eos_ids: list[int] = []
    try:
        gen_cfg = GenerationConfig.from_pretrained(str(spec.local_dir))
    except OSError:
        cfg = AutoConfig.from_pretrained(str(spec.local_dir), trust_remote_code=True)
        gen_cfg = GenerationConfig.from_model_config(cfg)

    raw_eos = gen_cfg.eos_token_id if gen_cfg.eos_token_id is not None else tokenizer.eos_token_id
    if isinstance(raw_eos, int):
        eos_ids.append(raw_eos)
    elif isinstance(raw_eos, (list, tuple)):
        eos_ids.extend(int(x) for x in raw_eos if x is not None)
    if tokenizer.eos_token_id is not None and int(tokenizer.eos_token_id) not in eos_ids:
        eos_ids.append(int(tokenizer.eos_token_id))
    assert eos_ids, f"Could not resolve stop_token_ids for {spec.key}"
    # Preserve order, deduplicate
    return list(dict.fromkeys(eos_ids))


def render_thinking_prompt(tokenizer, messages: list[dict[str, str]]) -> str:
    """Render chat template with enable_thinking=True (matching guru_passk/prepare.py)."""
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def build_vllm_speculative_config(spec: ModelSpec, spec_method: str | None = None) -> dict[str, Any] | None:
    """Return vLLM speculative_config matching guru_passk/config.py, or None when disabled."""
    method = spec.spec_method if (not spec_method or spec_method == "auto") else spec_method
    if method == "none":
        return None
    if method == "eagle3":
        eagle_dir = MODELS_DIR / "qwen3_4b_eagle3"
        if spec.key == "qwen3_4b" and (eagle_dir / "config.json").is_file():
            return {
                "method": "eagle3",
                "model": str(eagle_dir),
                "num_speculative_tokens": 3,
            }
        return None
    if method == "ngram":
        return {
            "method": "ngram",
            "num_speculative_tokens": 3,
            "prompt_lookup_min": 2,
            "prompt_lookup_max": 4,
        }
    raise ValueError(f"Unknown spec_method={method!r}; choose auto | eagle3 | ngram | none")
