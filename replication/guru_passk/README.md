# Reproduce the current GURU pass@8 evaluations

This kit evaluates exactly the frozen Qwen3-4B, SmolLM3-3B and OLMo-3-7B policies
in the December 15, 2026 PBS campaign: 20 trained adapters plus three starting
models, 23 policies in total. OLMo has no separate-full-critic checkpoint.
There are 495,328 planned completions, not training updates.

## Access and download

Repository: `tanmayambadkar/MLC-PPO-GURU-checkpoints-2026-12-15` (private).
An authorized collaborator needs a read-scoped HF token with access to this repository.
Use a fine-grained token scoped to this repository; do not share your general write token.
Alternatively the owner can move the private repository into a shared HF organization.
The benchmark snapshot is private; do not publish its questions or answers.
Original dataset and base-model access conditions still apply.

Authenticate with `hf auth login`, then obtain the kit:

```python
from huggingface_hub import HfApi, snapshot_download
repo = "tanmayambadkar/MLC-PPO-GURU-checkpoints-2026-12-15"
revision = HfApi().model_info(repo).sha
print("Record this release revision:", revision)
snapshot_download(repo, revision=revision, local_dir="guru-passk-release",
                  ignore_patterns=["adapters/**"])
```

Set `RELEASE_SHA` to that printed commit. Downloading the code does not download all
20 adapters; the cloud preparation job downloads the adapters into its persistent volume.
The `CHECKSUMS.sha256` file covers the release files. The loader verifies the frozen
input archive and adapter hashes. Adapter files are unmodified originals.

Run the CPU-compatible protocol checks before launching cloud work:

```bash
python -m unittest discover -s tests -p 'test_guru_passk*.py' -q
```

## Exact evaluation protocol

| Setting | Value |
|---|---|
| Benchmarks | GURU-193, MATH-500, GPQA Diamond-198, Zebra-200, AIME 2024/2025 (30 each), HiTab-1000, IFEval-541 |
| Independent responses per question | 8 |
| Metrics | pass@1/2/4/8 using the combinatorial estimator, mean fractional reward |
| Sampling | temperature 0.6, top-p 0.95; Qwen top-k 20, others unrestricted |
| Completion cap | Qwen/SmolLM3 16,384; OLMo 32,768 |
| Seeds | Exact `sample_seed` function and master seed 20261215 from the manifest |
| Prompts | Frozen token IDs, pinned model revisions, official chat templates; thinking enabled |
| EOS | Exact per-family stop-token list in the manifest |
| Drafting | Qwen EAGLE-3 (pinned AngelSlim revision); SmolLM3/OLMo n-gram drafting |
| Verifier | Bundled pinned GURU/verl reward code, same routing and answer extraction as PBS |
| GURU | Science excluded; score the full response |
| External suite | Score text after the last `</think>` if present |

Pass@k treats only reward 1 as exact success. Fractional rewards are reported separately.
A verifier crash is an error, never an incorrect answer. Every sample is saved for regrading.
The eight samples are reused for every reported k; this is not eight evaluation reruns.

## Run on Pushkar's Modal/B200 setup

From the downloaded `guru-passk-release` directory, install `modal` and authenticate it.
Create/use the same Modal secret name as Pushkar's PR: `huggingface-secret`, with
an environment key `HF_TOKEN` carrying authorized read access. Do not paste the token
into this document or any checked-in command.

First run a one-checkpoint AIME-2024 pilot (30 questions, eight samples each):

```bash
modal run --detach replication/guru_passk/modal_eval.py \
  --revision "$RELEASE_SHA" --policies qwen4b--base \
  --benchmarks aime2024 --shards 1 --max-num-seqs 128 --batch-size 256
```

Then the full matrix, using at most eight B200 generation containers:

```bash
modal run --detach replication/guru_passk/modal_eval.py \
  --revision "$RELEASE_SHA" --shards 8 --max-num-seqs 128 --batch-size 256
```

Select checkpoints with `--policies qwen4b--mean,smollm3--mean,olmo3--mean` and
benchmarks with `--benchmarks guru,math500`. Increase `--max-num-seqs` to 256 only
after a memory/throughput pilot; the 32K OLMo cap can substantially limit concurrency.
Generation concurrency is bounded by `max_containers=8`; change it intentionally to
fit the cloud budget. This setup incurs paid cloud usage only when invoked.

Use `--merge` only as a separately labeled throughput experiment. The default preserves
native LoRA execution and drafting. Merging, batching, GPU type and kernels can change
numerical samples even with identical seeds; the claim is protocol replication, not
bitwise-identical completions. Keep the same backend choices across compared methods.
The script uses frozen prompt IDs, not regenerated chat prompts.

All outputs persist on Modal volume `mlcppo-frozen-guru-passk`:

- `/release/results/<policy>/<benchmark>/shard-*/batch-*.jsonl.gz`: full text, token IDs, seeds, finish reason.
- `/release/results/.../generation.json`: measured token throughput.
- `/release/scored/<policy>/<benchmark>.jsonl.gz`: per-response rewards/errors.
- `/release/scored/<policy>/<benchmark>.jsonl.summary.json`: complete-benchmark scores.
- `/release/summary.json`: consolidated metrics.

Re-running the same command resumes complete generation batches. Keep shard counts
and the release SHA fixed when resuming. Grading is separate, network-blocked CPU
work in gVisor containers. No Hub secret or model volume is mounted in the graders.
Do not run the bundled code reward dispatcher directly on a host that holds credentials.

The cloud orchestrator has a 24-hour limit. If the full run exceeds it, rerun the command;
completed generation is cached. Unlike the PBS controller, this launcher does not
promise automatic multi-day continuation. Start with smaller checkpoint/benchmark
groups until the B200 pilot establishes the actual duration and cost.

## Loading a policy without the evaluation launcher

```python
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import json, pathlib, torch
root = pathlib.Path(snapshot_download(repo, revision=revision))
manifest = json.loads((root / "manifest.json").read_text())
policy = manifest["policies"]["qwen4b--mean"]
base = manifest["families"][policy["family"]]
model = AutoModelForCausalLM.from_pretrained(
    base["model"], revision=base["revision"], torch_dtype=torch.bfloat16)
model = PeftModel.from_pretrained(model, root / policy["adapter"])
tokenizer = AutoTokenizer.from_pretrained(base["model"], revision=base["revision"])
```

This is an inference release. Critic networks, optimizer states and training-resume
state are not required and are not included. Training token counts and original
checkpoint steps are recorded for every policy.
