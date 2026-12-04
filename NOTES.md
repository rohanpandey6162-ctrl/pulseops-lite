# NOTES — PulseOps Lite

## Design
- **Model:** `qwen2.5:7b` running locally via Ollama (OpenAI-compatible API), temperature 0, CPU-only. Cost: $0. Tokens and latency are recorded per step.
- **Agent loop (`src/agent.py`):** hand-written tool-calling loop, no framework. Each turn sends the history + tool schemas to the model, executes every tool call in the response, and appends one `tool` message per `tool_call_id` (an id is generated if the model omits one). Stops on a final answer or the step cap; the stop reason is recorded. Tool errors and injected faults are returned to the model as normal tool results, and retries are bounded per tool (≥3 attempts, so a tool that fails twice can still succeed).
- **Tools (`src/tools.py`):** the 5 brief tools with JSON schemas, `not_found` for unknown entities, ticket validation (P1–P4, team required), fault injection from the task's `fault` field, and **idempotent ticket drafts** (same team/priority/normalised title → same draft id), enforced in code, not by prompt.
- **Artifacts (`artifacts/vN/`):** system prompt, tool descriptions and few-shots are loaded from a versioned folder; every version is logged in `artifacts/CHANGELOG.md`.
- **Grader (`src/grader.py`):** separate metrics: outcome, tool selection (must_call / must_not_call), tool arguments / ticket fields, policy/refusal, groundedness (facts in the answer must appear in tool results), efficiency, and answer_contains / must_not_match. Rule-based wherever possible; the LLM is used only to classify the outcome and write a short critique.
- **Improvement loop (`src/improve.py`):** runs the current artifact on **train only**, aggregates failures per metric plus critiques, and asks the model for targeted, general edits. Candidates are rejected if they mention task ids, copy train prompt text, use real service names / PR numbers in rules, drop existing rules without a reason, or have malformed tool definitions. A candidate is kept only if the train score does not drop. Dev is used only for the baseline and final measurements.

## What the feedback loop changed
**Status:** the edit-only run (run 3) has finished and the final artifact, v3, has been measured on train and dev (3 runs per task). This section was updated after the first submission, which was made while the run was still going.

- **v3 (accepted by the loop's rule):** with few-shots frozen, the proposer added two rules to the v0 prompt: "Always include all required values from tool results in the answer." and "Correctly classify outcomes based on the assistant's response." Reason logged in the CHANGELOG: the weakest train metrics were `answer_contains` and `outcome`. Train score went 0.743 → 0.761 and pass rate 0.31 → 0.33, which is one more passing run out of 36 (T06 went 0/3 → 3/3, T12 went 2/3 → 0/3). That is a small change within noise, and the second rule is vague. On dev (measurement only) v3 is mixed: pass rate 0.17 → 0.39, but overall score 0.758 → 0.665 (see below).
- **v4 (rejected):** it added reworded versions of the same two rules and reworded the `get_service` description. Train score went 0.761 → 0.749 and pass rate 0.33 → 0.28, so it was rejected and **v3 is the final artifact**.
- **Run 2 (few-shot proposer, tightened validator):** no candidate. All 6 proposals were rejected before testing (few-shot tool calls with missing or unknown arguments, or real service names and PR numbers). Both iterations are logged as NO CANDIDATE.

**Superseded first attempt (v1, v2):** the first loop could also generate few-shots. Train score rose (0.743 → 0.809 → 0.823), but inspection showed the generated few-shots mirrored train situations with real entities (e.g. real PR numbers, the payments P2 case), contained wrong facts and had broken tool calls; v2 also regressed the fault-recovery task. I treated this as overfitting, marked v1/v2 as superseded, froze the few-shots at v0 and restricted the optimizer to edit-only changes on the system prompt and tool descriptions.

| Split | Baseline (v0) score / pass rate | Final (v3) score / pass rate |
|---|---|---|
| Train | 0.743 / 0.31 | 0.761 / 0.33 |
| Dev | 0.758 / 0.17 | 0.665 / 0.39 |

Full per-metric results: `metrics_report.md` (3 runs per task).

## What still fails
Based on the baseline (v0) and final (v3) grades. The overall result is **not a clear improvement**: on dev the pass rate rose (D02 now passes 3/3, D05 1/3) but the overall score fell from 0.758 to 0.665. Dev `outcome` fell 0.50 → 0.39, `efficiency` 0.75 → 0.67 and `tool_args` (one ticket task) 1.0 → 0.0, while `answer_contains` rose 0.33 → 0.67 and `tool_selection` 0.60 → 0.70. With 6 dev tasks, a couple of flips explain most of this. D03, D04 and D06 still pass 0 of 3 runs.
- **`answer_contains`** is weakest (v0: train 0.40, dev 0.33; v3 train 0.40, unchanged). Answers leave out required values: after a tool error the agent says "try again later" instead of retrying, and multi-tool answers miss the second lookup.
- **`outcome`** (v0: train 0.53, dev 0.50; v3 train 0.58). Unknown-entity questions are labelled "clarify" instead of "admit unknown", vague requests get answered instead of a clarifying question, and some fault-recovery answers read as "unknown".
- **`tool_selection`** (v0: train 0.70, dev 0.60). The agent skips `search_docs` for docs questions, skips `get_service` in multi-tool tasks, and calls `create_ticket_draft` on vague or refused requests.
- **`tool_args`** (v0: train 0.67). No ticket draft is created for some action tasks.
- With v3, 8 of the 12 train tasks still pass 0 of 3 runs.
- **Small evaluation set:** 12 train / 6 dev tasks, so one task flipping changes dev by ~17 points; differences should be read with that in mind.
- **Model capacity:** a 7B local model struggled to produce valid, generic improvement proposals and few-shots; a stronger model as the optimizer would likely help.
- **Judge bias:** the outcome judge and critique use the same model as the agent; most metrics are rule-based to limit this.

## How I used AI tools
- **Claude (chat)** to understand the brief, plan the architecture and review results; **Claude Code in VS Code** to write the code one step at a time. After each step I read the code, ran it and committed.
- I set rules up front in `CLAUDE.md` (no agent framework, no task-specific hard-coding, dev for measurement only, ≥3 retry attempts because one dev task fails a tool twice, ticket de-duplication in code).
- **One thing I corrected:** the first improvement loop raised the train score, but when I inspected the artifact, the AI-generated few-shots reused real service names and PR numbers from the train tasks, stated wrong facts and had broken tool calls. That improvement was overfitting, not real. I tightened the validator, froze the few-shots, limited the optimizer to editing the prompt and tool descriptions, and kept the rejected versions in the changelog for transparency.
- **Practical trade-off:** Ollama ran on CPU only, so I ran the baseline and improvement jobs one after another rather than in parallel.

## Hours spent
About 5–6 hours in total, including waiting on slow CPU model runs.