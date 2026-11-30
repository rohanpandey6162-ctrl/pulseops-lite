# PulseOps Lite

A small internal-ops assistant ("PulseOps") built around three pieces, all written from scratch with no agent framework:

- **Agent loop** (`src/agent.py`): a tool-calling loop over a local LLM (Ollama, `qwen2.5:7b`).
- **Grader** (`src/grader.py`): scores each run on 8 separate metrics and writes a short critique.
- **Improvement loop** (`src/improve.py`): uses grader output on the **train** split only to propose small edits to the agent's system prompt and tool descriptions (few-shots are frozen at v0). The **dev** split is measurement only.

Everything runs locally. Cost is $0.

## Requirements

- Python 3.10 or newer
- [Ollama](https://ollama.com) and the `qwen2.5:7b` model (about 4.7 GB download)
- About 8 GB of free RAM. A GPU is optional; on CPU only, expect roughly 20 to 60 seconds per agent run.

## Setup

**1. Install Ollama**

- Windows: `winget install Ollama.Ollama` (or download the installer from https://ollama.com/download)
- macOS / Linux: follow https://ollama.com/download

Open a new terminal afterwards so `ollama` is on your PATH. The Ollama server starts automatically; check with `ollama list`.

**2. Pull the model**

```
ollama pull qwen2.5:7b
```

**3. Create a virtual environment and install packages** (PowerShell shown; on macOS/Linux use `source .venv/bin/activate`)

```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**4. Create your `.env`** from the example (no API key is needed for Ollama; the value is a placeholder)

```
Copy-Item .env.example .env        # macOS/Linux: cp .env.example .env
```

`.env` holds `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY`. It is git-ignored; never commit it.

## Quick checks

```
python src/test_tools.py                 # 33 checks on the tools; ends with "All 33 checks passed."
python src/agent.py T01                  # run one task; prints each step and saves a trace in results/scratch/
python src/grader.py results/scratch/T01__v0.json   # grade that trace
```

## Reproduce the results

Run these in order from the project root with the virtual environment active. All three need Ollama running.

```
# 1. Baseline: artifact v0 on train and dev, 3 runs per task  ->  results/baseline/
python src/run.py --version v0 --split train dev --runs 3 --name baseline

# 2. Improvement: 2 iterations, train only  ->  new artifact versions (+ CHANGELOG.md), results/improve/
#    Re-running appends NEW versions after the existing ones. The versions in this repo came from
#    the "run 3: edit-only proposer" run (v3 accepted; v1 and v2 are superseded, see artifacts/CHANGELOG.md).
python src/improve.py --start v0 --iterations 2 --runs 3 --label "run 3: edit-only proposer"

# 3. Final: the last ACCEPTED artifact version on train and dev, 3 runs per task  ->  results/final/
#    v3 is the latest accepted version at submission time. If a later version was accepted
#    (check artifacts/CHANGELOG.md, or the "FINAL accepted version" line improve.py prints), use that instead.
python src/run.py --version v3 --split train dev --runs 3 --name final

# 4. Write the comparison report  ->  metrics_report.md (overwrites the committed one)
python src/report.py --baseline results/baseline --final results/final --out metrics_report.md
```

Note: the `metrics_report.md` committed in this repo was written before the final run finished, so it shows the baseline on train and dev plus train-only results for v1 to v3. Step 4 replaces it with the full baseline-vs-final comparison.

Timing on a CPU-only laptop: step 1 about 30 minutes, step 2 about an hour, step 3 about 30 minutes.
Any `run.py` command can be interrupted and re-run: runs that already have results for the same artifact version are skipped (add `--force` to redo them).
Step 2 reuses the baseline's train results, so run step 1 first.

## Where things are

| Path | What it is |
|---|---|
| `data/` | services, PRs, docs, and the train and dev task files |
| `src/tools.py` | the 5 tools, their schemas, fault injection, duplicate-ticket protection |
| `src/llm.py` | Ollama client (OpenAI-compatible API) |
| `src/agent.py` | the tool-calling loop and one-task CLI |
| `src/grader.py` | the 8 metrics and critique |
| `src/run.py` | run + grade a whole split N times |
| `src/improve.py` | the train-only improvement loop |
| `src/report.py` | builds `metrics_report.md` |
| `artifacts/vN/` | each agent version: `system_prompt.md`, `tool_descriptions.json`, `fewshots.json` |
| `artifacts/CHANGELOG.md` | what changed in each version and why, including rejected candidates |
| `results/<name>/<split>/` | one trace and one grade per run |
| `metrics_report.md` | baseline vs final, per metric, train and dev |
| `NOTES.md` | design notes |

## How the rules are enforced

- The agent only receives the task's prompt. It never sees the task id or the `expect` block. Injected tool faults go to the tools, not to the model.
- `improve.py` never reads the dev tasks. It rejects a candidate that mentions a task id or copies a run of words from a train prompt, and it keeps a candidate only if the train score and pass rate do not get worse.
- Duplicate ticket drafts are blocked in code (`src/tools.py`), not just by the prompt.
- The loop has a step cap (8) and records a stop reason. The same failing tool call is blocked after 3 failed attempts.

## Known limitations

- Ollama's OpenAI-compatible endpoint ignores the `num_ctx` setting, so the context window is Ollama's default (4096 tokens on the test machine), not the 8192 the code requests. Artifacts are kept small for this reason.
- The grader's outcome label and critique come from the same 7B model as the agent, so they can be wrong. The other metrics are rule-based.
- Temperature is 0, so the runs of one task are often nearly identical.
