# Evaluation throughput pilot — December 16, 2026

Single RTX A6000, BF16 vLLM 0.17.1, policy adapters unchanged. These timing pilots
are not benchmark accuracy evaluations and do not establish a full-campaign speedup.

| Comparison | Baseline tokens/s | Alternative tokens/s | Interpretation |
|---|---:|---:|---|
| SmolLM3 static32 vs rolling128, uniform 512 cap | 1,254 | 1,231 | Roughly tied; no heterogeneous tail |
| SmolLM3 static32 vs rolling128, saved-length replay | 953 | 1,092 | Rolling +14.6%; lengths scaled down 16-fold |
| SmolLM3 n-gram vs ordinary decoding, 4K cap | 971 | 1,045 | Ordinary +7.7%; same direction as independent short pilot |
| OLMo n-gram vs ordinary decoding, 4K cap | 201 | 157 | Retain n-gram; drafting +27.5% |

Selected: rolling pool 128; Qwen EAGLE-3; SmolLM3 ordinary decoding; OLMo n-gram.
The initial single-test 10% switching threshold retained SmolLM3 drafting. Following
the user's fastest-validated-backend preference, its two consistent pilot wins
(38% shorter, 7.7% longer) justified ordinary decoding. The selection revision is
recorded explicitly in backend_selection.json, including the initial decision.

Sixteen CPU regression checks pass. GPU integration completed two saved tasks
and sixteen responses on each of the three families (48 responses total).
Production retains eight responses/question, original prompt IDs and sampling
settings, and 16K/32K completion caps. Rollout uses saved-task boundaries; old
workers may remain active until their current task completes. The full runtime
benefit must be measured from subsequent production sessions, not multiplied
mechanically from these bounded pilots.

Implementation and operational details: [THROUGHPUT.md](../../replication/guru_passk/THROUGHPUT.md).
