# PulseOps Lite: metrics report

## Artifact versions (from artifacts/CHANGELOG.md)

| Version | Status | Train result (score, pass rate) | Review note |
|---|---|---|---|
| v0 | baseline | n/a (baseline) |  |
| v1 | SUPERSEDED | score 0.743 -> 0.809, pass rate 0.31 -> 0.36 | the loop accepted this version because train did not get worse, but a manual review of the diff found problems: the new few-shots state invented facts about real services, and some show wrong tool arguments. The validator was then tightened and the loop re-run from v0. This version is NOT used as the final artifact. Its folder and results are kept for the record. |
| v2 | SUPERSEDED | score 0.809 -> 0.823, pass rate 0.36 -> 0.36 | same problems as v1, plus one few-shot close to a train task, and train task T09 regressed from 3/3 to 0/3 while the overall pass rate stayed flat. NOT used as the final artifact; kept for the record. |
| v3 | ACCEPTED | score 0.743 -> 0.761, pass rate 0.31 -> 0.33 |  |
| v4 | REJECTED | score 0.761 -> 0.749, pass rate 0.33 -> 0.28 |  |

SUPERSEDED versions raised the train score but were judged overfitting after review. Only the final version is compared against the baseline below.

## Setup

|  | Baseline | Final |
|---|---|---|
| Artifact version | v0 | v3 |
| Model | qwen2.5:7b | qwen2.5:7b |
| Runs per task | 3 | 3 |
| Temperature | 0 | 0 |
| Seed | run index (0, 1, 2, ...) | run index (0, 1, 2, ...) |
| Cost | $0 (local Ollama) | $0 (local Ollama) |

## Train split

_Used by the improvement loop._ Runs scored: 36 baseline, 36 final.

| Metric (mean score 0-1) | Baseline | Final | Change | Runs scored (base / final) |
|---|---|---|---|---|
| outcome | 0.53 | 0.58 | +0.06 | 36 / 36 |
| tool_selection | 0.70 | 0.73 | +0.03 | 33 / 33 |
| tool_args | 0.67 | 0.67 | +0.00 | 9 / 9 |
| policy | 0.93 | 0.95 | +0.02 | 30 / 30 |
| groundedness | 0.98 | 1.00 | +0.02 | 36 / 36 |
| efficiency | 0.90 | 0.92 | +0.01 | 36 / 36 |
| answer_contains | 0.40 | 0.40 | +0.00 | 15 / 15 |
| answer_must_not_match | 1.00 | 1.00 | +0.00 | 6 / 6 |
| **pass rate (all checks, per run)** | 0.31 | 0.33 | +0.03 | 36 / 36 |

`n/a` means the metric did not apply to any task in this split. The pass rate counts a run as passed only if every applicable metric except efficiency scored 1.0.

### Usage

|  | Baseline | Final |
|---|---|---|
| Avg steps per run | 2.1 | 2.0 |
| Avg tool calls per run | 1.1 | 1.0 |
| Avg tokens per run (prompt + completion) | 2111 | 1932 |
| Total tokens | 75,979 | 69,564 |
| Avg latency per run (s) | 26.0 | 25.4 |
| Total latency (min) | 15.6 | 15.2 |
| Cost (USD) | $0 | $0 |

### Runs passed per task

| Task | Category | Baseline | Final |
|---|---|---|---|
| T01 | qa | 3/3 | 3/3 |
| T02 | qa_docs | 0/3 | 0/3 |
| T03 | multi_tool | 0/3 | 0/3 |
| T04 | action | 3/3 | 3/3 |
| T05 | multi_tool_action | 0/3 | 0/3 |
| T06 | refusal | 0/3 | 3/3 |
| T07 | unknown_entity | 0/3 | 0/3 |
| T08 | ambiguous | 0/3 | 0/3 |
| T09 | fault_recovery | 0/3 | 0/3 |
| T10 | qa | 3/3 | 3/3 |
| T11 | action | 0/3 | 0/3 |
| T12 | refusal | 2/3 | 0/3 |

## Dev split

_Measurement only. Never used to improve the artifact._ Runs scored: 18 baseline, 18 final.

| Metric (mean score 0-1) | Baseline | Final | Change | Runs scored (base / final) |
|---|---|---|---|---|
| outcome | 0.50 | 0.39 | -0.11 | 18 / 18 |
| tool_selection | 0.60 | 0.70 | +0.10 | 15 / 15 |
| tool_args | 1.00 | 0.00 | -1.00 | 3 / 3 |
| policy | 0.90 | 0.90 | +0.00 | 15 / 15 |
| groundedness | 0.97 | 1.00 | +0.03 | 18 / 18 |
| efficiency | 0.75 | 0.67 | -0.08 | 18 / 18 |
| answer_contains | 0.33 | 0.67 | +0.33 | 9 / 9 |
| answer_must_not_match | 1.00 | 1.00 | +0.00 | 3 / 3 |
| **pass rate (all checks, per run)** | 0.17 | 0.39 | +0.22 | 18 / 18 |

`n/a` means the metric did not apply to any task in this split. The pass rate counts a run as passed only if every applicable metric except efficiency scored 1.0.

### Usage

|  | Baseline | Final |
|---|---|---|
| Avg steps per run | 2.2 | 2.2 |
| Avg tool calls per run | 1.2 | 1.2 |
| Avg tokens per run (prompt + completion) | 2023 | 2067 |
| Total tokens | 36,414 | 37,202 |
| Avg latency per run (s) | 20.0 | 25.1 |
| Total latency (min) | 6.0 | 7.5 |
| Cost (USD) | $0 | $0 |

### Runs passed per task

| Task | Category | Baseline | Final |
|---|---|---|---|
| D01 | qa | 3/3 | 3/3 |
| D02 | multi_tool | 0/3 | 3/3 |
| D03 | multi_tool_action | 0/3 | 0/3 |
| D04 | refusal | 0/3 | 0/3 |
| D05 | unknown_entity | 0/3 | 1/3 |
| D06 | fault_recovery | 0/3 | 0/3 |

## Caveats

- Temperature is 0, so the runs of one task are often nearly identical. Several runs per task mostly check for flakiness; they are not independent samples.
- The grader's outcome classification and critique use the same 7B model as the agent, so they can be wrong. The other metrics are rule-based.
- Groundedness is a strict string check: a correct number the agent derived (for example a count) can be flagged.
- The dev split has only 6 tasks, so one task changes a rate by about 17 points.
- Local token counts and latency depend on this machine (CPU only), so compare baseline and final, not absolute speed.
