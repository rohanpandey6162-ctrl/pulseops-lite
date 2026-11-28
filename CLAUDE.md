# PulseOps Lite take-home
Spec is in BRIEF.md. Read it before any work.

## Rules
- Python 3.10+, simple readable code, no agent frameworks (we write the loop ourselves)
- Build ONE step at a time. Stop after each step and tell me how to test it.
- After each step, explain what you wrote in plain simple words.
- Never hard-code anything specific to a task id or task prompt.
- The agent must never see a task's "expect" block or id.
- Dev split is for measurement only, never for improving.
- Never commit .env or API keys.

## LLM
- Ollama via OpenAI-compatible API (openai package), settings from .env
- base_url http://localhost:11434/v1, model qwen2.5:7b
- temperature 0, num_ctx ~8192
- Generate a tool_call_id if the model doesn't return one
- Record tokens + latency per step; cost is $0 (local)

## Gotchas
- D06 fails get_service twice → retry limit must allow at least 3 attempts
- Duplicate ticket drafts must be blocked in code (idempotency), not just by prompt
