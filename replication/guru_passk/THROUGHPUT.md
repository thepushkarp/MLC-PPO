# Evaluation scheduling and backend selection

The scientific protocol is unchanged: frozen policy weights and prompt IDs, eight
seeded responses per question, the original stop tokens, temperature/top-p/top-k,
16K completion caps for Qwen/SmolLM3 and 32K for OLMo. Generation changes are not
claims of bitwise-equivalent samples across different batching/kernel paths.

## Rolling scheduler

`guru_passk/rolling.py` submits requests through the same vLLM 0.17.1 engine's
`add_request`/`step` interface, using final-only outputs. A bounded pool of 128
requests spans original tasks from the same policy. The GPU's sequence limits
remain 32 for Qwen/SmolLM3 and eight for OLMo; this change maintains a backlog
rather than increasing the GPU memory budget.

Every completed response is checkpointed immediately. Once all responses in an
original 32-response file are present, that file is written atomically and the
temporary individual response files are removed. Original task IDs, seeds and
batch-file layout remain compatible with the CPU graders and reports. Completed
legacy batches and interrupted rolling tasks resume without regenerating saved
responses. A task is released to grading only when every expected response exists.

Sessions claim at most 16 tasks and stop claiming new tasks after one hour, then
drain their existing requests. The outer worker retains its 48-hour retirement
target and 72-hour PBS limit. Policy switches drain the engine and clear the
prefix cache before loading a new adapter. No pool mixes policies.

`queue.retire_workers` lets old workers finish their current task before exiting.
A database trigger prevents even an already-running legacy process from claiming
another task; its claim rolls back and the controller submits a replacement.
An expected retirement message in a legacy worker log is not a failed evaluation.

## Validation and timing

`benchmark.py` compares static32 and rolling128 under identical short requests,
and compares n-gram drafting with ordinary decoding. The initial 512-token SmolLM3
pilot hit its cap almost everywhere. It checks the engine interface but does not
measure the long-tail scheduling problem.

`trace_replay.py` uses actual saved response lengths from GURU, MATH-500, GPQA,
and Zebra. It scales lengths down by 16 and uses them as per-request timing caps,
with the same ordering in both scheduler modes. This is a bounded scheduling
replay, not an accuracy evaluation or a measured full-suite speedup.

`rolling_integration.py` validates adapters, request identities, queue completion,
and saved files on all three model families. `backend_benchmark.py` compares
drafted and ordinary decoding with a 4,096-token timing cap, separately for
SmolLM3 and OLMo. Qwen's learned EAGLE-3 stays enabled. A backend changes when
its longer pilot shows at least a 10% gain in generated tokens/second, or a gain
above 5% is confirmed by an independent shorter pilot exceeding 10%.
All pilot caps are confined to timing jobs; production caps remain unchanged.

`promote_scheduler.py` enables rolling only after successful integration and a
positive trace-replay result. A temporary seventh-worker cap leaves one of the
eight evaluation GPU allocations for pilots; all eight are restored afterward.
Backend decisions are read at policy activation and recorded as
`actual_draft_method` in each completed task's metadata. Earlier samples retain
their original per-response `draft_method` labels.

Runtime artifacts are under `runs/guru_passk_2026_12_15/`:

- `scheduler_migration.json`: handoff and pilot job provenance.
- `throughput_pilot/`: timing runs and GPU integration checks.
- `scheduler.json`: selected scheduling mode and measured pilot ratios.
- `backends.json`: independently selected generation backend per model.
- `rolling_sessions/`: actual generation time/token totals for overlapping tasks.

Task elapsed times overlap under rolling scheduling. Do not sum them to infer
GPU-hours or aggregate throughput; use session timing or PBS accounting instead.
Re-estimate the campaign ETA from full-length production progress after rollout.
