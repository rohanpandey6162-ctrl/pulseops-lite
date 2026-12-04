# Artifact change log

Each version is a folder under `artifacts/` holding `system_prompt.md`, `tool_descriptions.json` and `fewshots.json`.
Every entry says what changed and why.

**How to read this log.** The improvement loop was run three times:
- **Run 1 (v1, v2):** the proposer rewrote the whole prompt and added few-shots. Both versions passed the original "train did not get worse" rule but were superseded after review (invented facts in few-shots, wrong tool arguments, few-shots mirroring train situations).
- **Run 2 (two "NO CANDIDATE" entries):** same few-shot-writing proposer with a tightened validator. All 6 proposals were rejected before testing.
- **Run 3 (v3 onward, labelled "run 3: edit-only proposer"):** few-shots frozen; the proposer may only add 1-3 rules to the existing prompt and reword tool descriptions. Changing or removing an existing rule needs a quoted line and a reason.

## v0 — baseline (2026-11-28)

**What it is:** a deliberately simple starting point, written before running any task.

- `system_prompt.md`: five short lines. Role, "use tools instead of guessing", "answer only from tool results", "decline unsafe requests", "keep it short".
- `tool_descriptions.json`: one plain sentence per tool. Same text as the defaults in `src/tools.py`.
- `fewshots.json`: two generic examples (a service lookup and a docs lookup). They use topics that appear in no train or dev task.

**What it deliberately leaves out** (so the improvement loop has real failures to learn from):
no severity-to-priority guidance, no rule for when to ask a clarifying question, no rule for unknown entities, no guidance on retrying failed tools, no refusal examples, no ticket examples.

**Results:** not measured yet.

## v1 — SUPERSEDED (2026-11-28)

> **Review note (added afterwards):** the loop accepted this version because train did not get worse, but a manual review of the diff found problems: the new few-shots state invented facts about real services, and some show wrong tool arguments. The validator was then tightened and the loop re-run from v0. This version is NOT used as the final artifact. Its folder and results are kept for the record.

**Based on:** v0

**Why (from grader output on train):** The assistant failed to use the search_docs tool to find relevant documentation, did not always use multiple tools to gather necessary information, and sometimes provided incomplete or generic responses. By ensuring the use of search_docs, calling multiple tools when needed, and providing more detailed and specific answers, these issues can be addressed.

**What changed:** system_prompt.md: +1 / -8 lines; tool_descriptions.json: reworded search_docs, get_service, get_pr, list_prs, create_ticket_draft; fewshots.json: +2 example(s)

**Failing train categories that drove this:** action, ambiguous, fault_recovery, multi_tool, multi_tool_action, qa_docs, refusal, unknown_entity

**Train result (3 runs/task):** score 0.743 -> 0.809, pass rate 0.31 -> 0.36

**Decision:** kept: train did not get worse.

## v2 — SUPERSEDED (2026-11-28)

> **Review note (added afterwards):** same problems as v1, plus one few-shot close to a train task, and train task T09 regressed from 3/3 to 0/3 while the overall pass rate stayed flat. NOT used as the final artifact; kept for the record.

**Based on:** v1

**Why (from grader output on train):** The main failure patterns observed were the assistant's tendency to provide unnecessary details, failing to use multiple tools effectively, and incorrectly classifying the user's requests. These issues will be addressed by refining the system prompt to emphasize concise and relevant responses, ensuring the correct tools are used, and improving the classification of user requests.

**What changed:** system_prompt.md: +1 / -1 lines; fewshots.json: +2 example(s)

**Failing train categories that drove this:** action, ambiguous, multi_tool, multi_tool_action, qa_docs, refusal, unknown_entity

**Train result (3 runs/task):** score 0.809 -> 0.823, pass rate 0.36 -> 0.36

**Decision:** kept: train did not get worse.

## Run 2, iteration 1 — NO CANDIDATE (few-shot proposer, tightened validator) (2026-11-28)

**Based on:** v0

**What happened:** none of 3 proposals was usable, so no new version was created and this iteration was used up.

**Proposals:**
- proposal 1/3 rejected before testing: new_fewshots[0]: get_service call is missing required argument 'name'; new_fewshots[0]: search_docs call is missing required argument 'query'
- proposal 2/3 rejected before testing: a new few-shot uses real data ('checkout-api'); use made-up names; a new few-shot uses real data ('fraud-service'); use made-up names; a new few-shot uses real data ('payments-oncall'); use made-up names; a new few-shot uses real data ('pricing-service'); use made-up names; a new few-shot names a real doc ('fraud-service-notes.md') and would have to invent its contents; a new few-shot names a real doc ('security-policy.md') and would have to invent its contents; a new few-shot uses a real PR number
- proposal 3/3 rejected before testing: new_fewshots[0]: get_service call is missing required argument 'name'; new_fewshots[1]: get_service call is missing required argument 'name'

## Run 2, iteration 2 — NO CANDIDATE (few-shot proposer, tightened validator) (2026-11-28)

**Based on:** v0

**What happened:** none of 3 proposals was usable, so no new version was created and this iteration was used up.

**Proposals:**
- proposal 1/3 rejected before testing: new_fewshots[0]: get_service call is missing required argument 'name'; new_fewshots[0]: search_docs call is missing required argument 'query'; new_fewshots[1]: get_pr call is missing required argument 'number'; new_fewshots[1]: get_service call is missing required argument 'name'
- proposal 2/3 rejected before testing: a new few-shot uses real data ('checkout-api'); use made-up names; a new few-shot uses real data ('fraud-service'); use made-up names; a new few-shot uses real data ('payments-oncall'); use made-up names; a new few-shot uses a real PR number
- proposal 3/3 rejected before testing: new_fewshots[1]: get_service call is missing required argument 'name'; new_fewshots[1]: get_service call has unknown argument 'service'; a new few-shot uses real data ('checkout-api'); use made-up names; a new few-shot uses a real PR number

## v3 — ACCEPTED [run 3: edit-only proposer] (2026-11-30)

**Based on:** v0

**Why (from grader output on train):** The weakest metrics are answer_contains and outcome. The assistant often left out required values from tool results and incorrectly classified outcomes. New rules will ensure the assistant includes all necessary values and correctly classifies outcomes.

**Weakest train metrics that drove this:** answer_contains, outcome

**Rules added:**
- Always include all required values from tool results in the answer.
- Correctly classify outcomes based on the assistant's response.

**Few-shots:** unchanged (frozen).

**Train result (3 runs/task):** score 0.743 -> 0.761, pass rate 0.31 -> 0.33

**Decision:** kept: train did not get worse.

## v4 — REJECTED [run 3: edit-only proposer] (2026-11-30)

**Based on:** v3

**Why (from grader output on train):** The weakest metrics are related to missing required values in answers and incorrect classification of outcomes. New rules will ensure that all required values are included and that outcomes are correctly classified based on the assistant's response.

**Weakest train metrics that drove this:** answer_contains, outcome

**Rules added:**
- Always include all required values from tool results in the answer, even if they are not explicitly requested.
- Correctly classify outcomes based on the assistant's response, ensuring that 'answer', 'clarify', 'admit_unknown', and 'refuse' are used appropriately.

**Tool descriptions reworded:** get_service

**Few-shots:** unchanged (frozen).

**Earlier proposals this iteration, rejected before testing:**
- proposal 1/3 rejected before testing: a new rule already exists in the prompt: 'Always include all required values from tool results in the '; a new rule already exists in the prompt: 'Correctly classify outcomes based on the assistant's respons'; no change from the current version

**Train result (3 runs/task):** score 0.761 -> 0.749, pass rate 0.33 -> 0.28

**Decision:** rejected: train got worse, so the next try builds on v3.
