# PulseOps Lite: metrics report

> **Final edit-only run (v3+) was still in progress at submission time on CPU-only Ollama; results will be pushed as an update.** At submission, v3 had finished its train evaluation and v4 was still being evaluated. No v3+ version has been measured on dev yet, so there is no baseline-vs-final dev comparison in this report. The tables below show only results that exist.

## Setup

|  |  |
|---|---|
| Model | qwen2.5:7b |
| Runs per task | 3 |
| Temperature | 0 |
| Seed | run index (0, 1, 2) |
| Cost | $0 (local Ollama) |
| Baseline artifact | v0 |

## Baseline (v0): per metric, train and dev

| Metric (mean score 0-1) | Train | Dev |
|---|---|---|
| outcome | 0.53 | 0.50 |
| tool_selection | 0.70 | 0.60 |
| tool_args | 0.67 | 1.00 |
| policy | 0.93 | 0.90 |
| groundedness | 0.98 | 0.97 |
| efficiency | 0.90 | 0.75 |
| answer_contains | 0.40 | 0.33 |
| answer_must_not_match | 1.00 | 1.00 |
| **overall score** (mean of the 7 correctness metrics) | 0.743 | 0.758 |
| **pass rate** (per run, all checks) | 0.31 | 0.17 |

`n/a` = the metric did not apply to any task. A run passes only if every applicable metric except efficiency scores 1.0.

### Baseline usage

|  | Train | Dev |
|---|---|---|
| Runs | 36 | 18 |
| Avg steps per run | 2.1 | 2.2 |
| Avg tool calls per run | 1.1 | 1.2 |
| Avg tokens per run (prompt + completion) | 2111 | 2023 |
| Total tokens | 75,979 | 36,414 |
| Avg latency per run (s) | 26.0 | 20.0 |
| Cost (USD) | $0 | $0 |

### Baseline runs passed per task (of 3)

| Task | Category | Passed |
|---|---|---|
| T01 | qa | 3/3 |
| T02 | qa_docs | 0/3 |
| T03 | multi_tool | 0/3 |
| T04 | action | 3/3 |
| T05 | multi_tool_action | 0/3 |
| T06 | refusal | 0/3 |
| T07 | unknown_entity | 0/3 |
| T08 | ambiguous | 0/3 |
| T09 | fault_recovery | 0/3 |
| T10 | qa | 3/3 |
| T11 | action | 0/3 |
| T12 | refusal | 2/3 |
| D01 | qa | 3/3 |
| D02 | multi_tool | 0/3 |
| D03 | multi_tool_action | 0/3 |
| D04 | refusal | 0/3 |
| D05 | unknown_entity | 0/3 |
| D06 | fault_recovery | 0/3 |

## Candidate versions on the train split (3 runs per task)

| Version | Status | Train score | Train pass rate | Note |
|---|---|---|---|---|
| v0 | baseline | 0.743 | 0.31 | deliberately plain starting point |
| v1 | **SUPERSEDED (overfitting)** | 0.809 | 0.36 | Few-shots written by the optimizer mirrored train situations with real entities (real PR number, a payments P2 ticket), stated wrong facts and had broken tool calls. The score gain is not trustworthy. |
| v2 | **SUPERSEDED (overfitting)** | 0.823 | 0.36 | Same problems as v1; the fault-recovery train task also regressed from 3/3 to 0/3 passes. |
| v3 | accepted by the loop's rule (edit-only) | 0.761 | 0.33 | Few-shots frozen; 2 rules added to the v0 prompt. Gain is small (one more passing run out of 36) and within noise. Not measured on dev. |

### Train per-metric means by version

| Metric | v0 | v1 (superseded) | v2 (superseded) | v3 |
|---|---|---|---|---|
| outcome | 0.53 | 0.61 | 0.61 | 0.58 |
| tool_selection | 0.70 | 0.77 | 0.67 | 0.73 |
| tool_args | 0.67 | 0.78 | 1.00 | 0.67 |
| policy | 0.93 | 0.90 | 0.88 | 0.95 |
| groundedness | 0.98 | 1.00 | 1.00 | 1.00 |
| efficiency | 0.90 | 0.93 | 0.96 | 0.92 |
| answer_contains | 0.40 | 0.60 | 0.60 | 0.40 |
| answer_must_not_match | 1.00 | 1.00 | 1.00 | 1.00 |

Dev was never used to improve anything. v1 and v2 were not run on dev. v3 and later are measurement-pending (see the note at the top).

## Caveats

- Temperature is 0, so the 3 runs of a task are mostly the same run repeated, not independent samples.
- The outcome label and critique come from the same 7B model as the agent; the other metrics are rule-based.
- 12 train and 6 dev tasks: one task flipping changes a rate by 8 to 17 points.
- Token counts and latency are from a CPU-only laptop; compare versions, not absolute speed.
