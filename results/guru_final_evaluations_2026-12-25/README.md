# Final GURU-trained checkpoint evaluations

Published December 25, 2026. The sampled campaign completed December 21, 2026.

**Complete: 23 policies, 8 benchmarks, 184 checkpoint–benchmark comparisons,
7,797 generation tasks, 495,328 sampled responses.** All questions have eight
samples. There are no failed tasks or recorded scoring errors in this campaign.
Three policies are starting-model controls; the other twenty are retained final
GURU-trained policy adapters after approximately 10M generated training tokens.

This snapshot contains our PBS experiments. It does not combine the separate
Modal/Slurm experiments and DAPO results reported in PR #2.

## Tables and downloads

- [Full greedy exact-accuracy / pass@8 tables](greedy_and_pass8_full_results.md).
- [Excel workbook](greedy_and_pass8_full_results.xlsx): full scores, all metrics, and rank variants across nine sheets.
- [All metrics in one CSV](greedy_and_pass8_full_results.csv): greedy exact accuracy and mean reward; sampled pass@1/2/4/8 and mean reward; token counts and checkpoint metadata. Percentage columns are 0–100.
- [Sampled evaluation CSV](pass_at_k.csv): original final output, with probabilities/rewards on a 0–1 scale.
- [All average-rank tables](AVERAGE_RANKS.md).
- [Final sampled ranks](final_average_ranks.csv) and [greedy + sampled rank variants](greedy_and_pass8_average_ranks.csv).
- [Historical greedy reward ranks](older_single_pass_average_ranks.csv) and [per-benchmark ranks/scores](older_single_pass_per_benchmark_ranks.csv).
- [Checkpoint and protocol manifest](model_and_protocol_manifest.json).

## Main summary: sampled mean-reward rank

Lower is better; equal weight across eight benchmarks. This is not a pass@8 ranking.

| Method | Qwen3-4B | SmolLM3-3B | OLMo3-7B |
|---|---:|---:|---:|
| Starting model | 4.25 | 4.75 | 5.19 |
| Mean MLC-PPO | 2.75 | 2.88 | 4.25 |
| Independent MLC-PPO | 6.56 | 5.31 | 1.88 |
| Final-head PPO | 5.25 | 6.13 | 3.44 |
| Full-critic PPO | 5.44 | 5.94 | Not run |
| GRPO | 3.50 | 4.19 | 5.44 |
| RLOO | 3.75 | 4.19 | 5.06 |
| POISE adaptation | 4.50 | 2.63 | 2.75 |

Qwen and SmolLM3 compare eight methods; OLMo compares seven. Compare ranks within
families. The tables are single-training-seed observations, not significance tests.

## Protocol

| Setting | Value |
|---|---|
| Models | Qwen/Qwen3-4B; HuggingFaceTB/SmolLM3-3B; allenai/Olmo-3-7B-Instruct-DPO |
| Training | GURU, science excluded; approximately 10M generated tokens; seed 42; frozen final policy checkpoints for evaluation |
| Benchmarks | GURU-193, MATH-500, AIME24-30, AIME25-30, GPQA Diamond-198, Zebra-200, HiTab-1000, IFEval-541 |
| Historical greedy | One response/question, temperature 0 |
| New sampled evaluation | Eight responses/question, temperature 0.6, top-p 0.95 |
| Sampled top-k | 20 for Qwen; unrestricted for SmolLM3 and OLMo |
| Response caps | 16,384 tokens for Qwen/SmolLM3; 32,768 for OLMo, per attempt |
| Prompting | Pinned model revisions; official chat templates, thinking enabled; exact prepared token IDs held fixed for the sampled campaign |
| Sampling seed | 20261215, expanded per model family / benchmark / question / sample with guru_passk.io.sample_seed |
| Correctness | Reward exactly 1; fractional verifier reward is retained separately |
| GURU scoring | Full response |
| External scoring | Text after the last </think> marker, when present |

For n=8 sampled outcomes and c fully correct outcomes for a problem, pass@k is
`1 - C(n-c,k)/C(n,k)`. Average this over problems; pass@1 is mean sample exact
accuracy, while pass@8 is the fraction of questions solved at least once. Mean
verifier reward can differ from pass@1 when partial credit is supported.

Greedy and sampled runs use different inference budgets and decoding protocols.
The side-by-side full tables compare exact correctness; the earlier reward-rank
summary includes partial credit, notably for GURU and Zebra. Neither score is
silently substituted for the other.

Ranks are computed separately for every model and benchmark, with higher score
ranked first and average occupied ranks for ties. Average the eight ranks with
equal benchmark weights. Thus AIME's 30 problems receive the same benchmark
weight as HiTab's 1,000. Raw ranks are not directly comparable across families
with different numbers of competing methods.

## Score-level evidence and checks

- [Sampled per-response outcomes](sampled_per_response.csv.gz): 495,328 rows; IDs, seeds, reward, generated length and finish reason.
- [Sampled per-question aggregates](sampled_per_question.csv.gz): 61,916 rows; eight-sample counts, pass@k, mean reward, generated tokens and truncations.
- [Historical greedy outcomes](greedy_per_question.csv.gz): 61,916 rows; one outcome per question/checkpoint.
- [Validation record](validation.json): all sampled aggregates and greedy exact scores recomputed from the outcome records; checkpoint steps matched between protocols.
- [Marginal problem-bootstrap intervals](problem_bootstrap_intervals.json): conditional on the fixed checkpoints and collected samples. These are not paired method-difference intervals or training-seed confidence intervals.
- [File checksums](CHECKSUMS.sha256).

The public outcome files exclude prompts, reference answers, generated responses,
model weights and optimizer states. The IDs allow paired comparisons without
publishing the underlying benchmark content. Full response text remains in the
private research files for regrading.

Qwen uses EAGLE-3. SmolLM3 started with n-gram drafting and later switched to
ordinary decoding after throughput tests; OLMo retains n-gram drafting. Generation
also migrated from fixed batches to a bounded rolling request pool. The scientific
sampling settings stayed fixed, but batching/kernel paths do not promise bitwise
identical samples. [Selected backend configuration](selected_generation_backends.json)
and [throughput measurements](../evaluation_throughput_2026-12-16/README.md) document this.

## Reproduce the ranks

From the repository root:

```bash
python scripts/analysis/recompute_published_guru_ranks.py results/guru_final_evaluations_2026-12-25
```

This checks every published greedy-reward, sampled-reward, sampled-pass@1 and
sampled-pass@8 average rank from the aggregate CSVs; no models or private datasets
are required. The report builder and score-only exporter are in scripts/analysis/.
The exporter requires access to the original private evaluation files.

Checkpoints and frozen inputs for authorized collaborators remain available through
[the private HF release](https://huggingface.co/tanmayambadkar/MLC-PPO-GURU-checkpoints-2026-12-15).
Base-model revisions, checkpoint steps, training token counts and adapter hashes
are recorded in model_and_protocol_manifest.json.
