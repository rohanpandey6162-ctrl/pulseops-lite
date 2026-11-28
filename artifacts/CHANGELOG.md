# Artifact change log

Each version is a folder under `artifacts/` holding `system_prompt.md`, `tool_descriptions.json` and `fewshots.json`.
Every entry says what changed and why.

## v0 — baseline (2026-11-28)

**What it is:** a deliberately simple starting point, written before running any task.

- `system_prompt.md`: five short lines. Role, "use tools instead of guessing", "answer only from tool results", "decline unsafe requests", "keep it short".
- `tool_descriptions.json`: one plain sentence per tool. Same text as the defaults in `src/tools.py`.
- `fewshots.json`: two generic examples (a service lookup and a docs lookup). They use topics that appear in no train or dev task.

**What it deliberately leaves out** (so the improvement loop has real failures to learn from):
no severity-to-priority guidance, no rule for when to ask a clarifying question, no rule for unknown entities, no guidance on retrying failed tools, no refusal examples, no ticket examples.

**Results:** not measured yet.
