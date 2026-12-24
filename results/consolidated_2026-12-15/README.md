# Collected results — 2026-12-15

Snapshot: 2026-12-15T17:54:19.194219-05:00. This snapshot contains **2,823 evaluation metric rows** across **15 experiment settings**, with **1,652 latest-completed metric rows**. Multiple metrics for a benchmark are separate rows; these counts are not numbers of independent experiments.

## Files

- [Readable tables](TABLES.md): latest completed scores, linked to source summaries.
- [Excel workbook](all_results.xlsx): all milestones, individual experiment sheets, source inventory, offline studies and training measurements.
- [Every evaluation measurement](all_evaluations.csv) and [latest completed measurements](latest_completed_evaluations.csv).
- [Offline critic studies and audits](offline_diagnostics.json).
- [Training measurements](training_measurements.csv): trainer-side memory and logged elapsed times.
- [Evidence checksums](evidence_manifest.json): source summaries, training configurations, metrics and resume metadata.
- [Source inventory](source_inventory.csv): also lists auxiliary reports that are not normalized benchmark scores.

## Interpretation

- Keep greedy and sampled results separate. Caps and sample counts differ across protocols; Qwen3-4B sampled external AIME2025 uses 32 samples per question.
- GURU uses 193 held-out problems in five domains, excluding science. Exact success and fractional verifier reward are distinct metrics.
- Most research comparisons use one training seed. Numerical differences alone do not establish statistical significance.
- Phi separate-critic training stopped around 5M. Missing evaluations are not zeros. Earlier and partial evaluations remain explicitly labeled.
- POISE entries are our matched PCA/ridge adaptation, not a claim of exact official implementation fidelity.
- Older GSM8K value-prediction labels were found problematic. Those results are retained as historical measurements, not clean evidence of mathematical calibration.
- Trainer peak allocation excludes independent vLLM-process allocations. Summed logged segment time is not complete end-to-end GPU-hours.
- Historical experiments vary in prompting, context cap, architecture and training recipe. Do not pool them into one overall algorithm average.

## Rebuilding the aggregate files

Install `openpyxl`, then run from the repository root:

```bash
python analysis/consolidate_all_results.py \
  --source-root results/consolidated_2026-12-15/evidence \
  --output-dir ../rebuilt
```

The normalized evaluation measurements can be rebuilt from the included evidence. The rebuilt snapshot timestamp and auxiliary-source inventory may differ. No model weights, optimizer tensors, dataset rows, generated completions, credentials or scheduler logs are included in this package.
