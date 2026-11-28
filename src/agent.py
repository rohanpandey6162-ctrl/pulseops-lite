"""Our own tool-calling loop. No agent framework.

Run one task by id:   python src/agent.py T01
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from llm import LLM
from tools import ToolBox, get_tool_schemas

ROOT = Path(__file__).resolve().parent.parent
MAX_STEPS = 8        # max model calls per run
MAX_ATTEMPTS = 3     # the same call (tool + args) may FAIL this many times, then it is blocked


# ---------------------------------------------------------------- artifact

def load_artifact(version):
    """Read the agent's prompt, tool descriptions and few-shots from artifacts/<version>/."""
    folder = ROOT / "artifacts" / version
    return {
        "version": version,
        "system_prompt": (folder / "system_prompt.md").read_text(encoding="utf-8").strip(),
        "tool_descriptions": json.loads((folder / "tool_descriptions.json").read_text(encoding="utf-8")),
        "fewshots": json.loads((folder / "fewshots.json").read_text(encoding="utf-8")),
    }


def build_messages(artifact, user_prompt):
    """system prompt, then the few-shot conversations, then the real question."""
    messages = [{"role": "system", "content": artifact["system_prompt"]}]
    for example in artifact["fewshots"]:
        messages.extend(example["messages"])
    messages.append({"role": "user", "content": user_prompt})
    return messages


# ---------------------------------------------------------------- the loop

def run_agent(prompt, fault=None, version="v0", llm=None, max_steps=MAX_STEPS):
    """Run the agent on one question and return a trace dict.

    The agent only gets the prompt. `fault` is passed to the tools (the environment),
    never to the model. No task id and no expected answer ever reach this function.
    """
    artifact = load_artifact(version)
    llm = llm or LLM()
    toolbox = ToolBox(fault=fault)
    tool_schemas = get_tool_schemas(artifact["tool_descriptions"])
    messages = build_messages(artifact, prompt)

    steps = []
    failures = {}          # (tool, args) -> how many times it failed
    final_answer = None
    stop_reason = "max_steps"
    error = None
    run_start = time.perf_counter()

    for step_number in range(1, max_steps + 1):
        try:
            reply = llm.chat(messages, tool_schemas)
        except Exception as exc:  # e.g. Ollama not running
            stop_reason, error = "llm_error", f"{type(exc).__name__}: {exc}"
            break

        step = {
            "step": step_number,
            "latency_s": reply["latency_s"],
            "prompt_tokens": reply["prompt_tokens"],
            "completion_tokens": reply["completion_tokens"],
            "assistant_content": reply["content"],
            "tool_calls": [],
        }
        steps.append(step)

        # No tool calls -> the model is giving its final answer.
        if not reply["tool_calls"]:
            final_answer = reply["content"]
            stop_reason = "final_answer" if final_answer.strip() else "empty_response"
            break

        # Record the assistant turn ONCE, with ALL of its tool calls...
        messages.append({
            "role": "assistant",
            "content": reply["content"],
            "tool_calls": [{"id": c["id"], "type": "function",
                            "function": {"name": c["name"], "arguments": c["arguments"]}}
                           for c in reply["tool_calls"]],
        })
        # ...then answer EVERY call with a tool message carrying the same id.
        for call in reply["tool_calls"]:
            record = execute_call(call, toolbox, failures)
            step["tool_calls"].append(record)
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": json.dumps(record["result"])})

    return {
        "trace_version": 1,
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "artifact_version": version,
        "llm": llm.settings(),
        "prompt": prompt,
        "stop_reason": stop_reason,
        "error": error,
        "final_answer": final_answer,
        "steps": steps,
        "tickets": [ToolBox._public(t) for t in toolbox.tickets],
        "totals": {
            "steps": len(steps),
            "tool_calls": sum(len(s["tool_calls"]) for s in steps),
            "prompt_tokens": sum(s["prompt_tokens"] or 0 for s in steps),
            "completion_tokens": sum(s["completion_tokens"] or 0 for s in steps),
            "latency_s": round(time.perf_counter() - run_start, 3),
            "cost_usd": 0.0,  # local model
        },
    }


def execute_call(call, toolbox, failures):
    """Run one tool call. Errors (bad JSON, faults, retry limit) become results the model can read."""
    started = time.perf_counter()
    blocked = False
    try:
        arguments = json.loads(call["arguments"] or "{}")
    except json.JSONDecodeError:
        arguments = call["arguments"]
        result = {"error": "invalid_arguments", "message": "Arguments were not valid JSON."}
    else:
        key = (call["name"], json.dumps(arguments, sort_keys=True))
        if failures.get(key, 0) >= MAX_ATTEMPTS:
            blocked = True
            result = {"error": "retry_limit_reached",
                      "message": f"This exact call already failed {MAX_ATTEMPTS} times. "
                                 "Do not retry it; tell the user what went wrong."}
        else:
            result = toolbox.execute(call["name"], arguments)
            if "error" in result:
                failures[key] = failures.get(key, 0) + 1
    return {"id": call["id"], "name": call["name"], "arguments": arguments, "result": result,
            "blocked": blocked, "duration_s": round(time.perf_counter() - started, 4)}


def save_trace(trace, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(trace, indent=2), encoding="utf-8")
    return path


# ---------------------------------------------------------------- command line

def find_task(task_id):
    for name in ("tasks_train.jsonl", "tasks_dev.jsonl"):
        for line in (ROOT / "data" / name).read_text(encoding="utf-8").splitlines():
            if line.strip():
                task = json.loads(line)
                if task["id"] == task_id:
                    return task
    raise SystemExit(f"No task with id '{task_id}'.")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Run the agent on one task.")
    parser.add_argument("task_id", help="e.g. T01 or D06")
    parser.add_argument("--version", default="v0", help="artifact version folder (default v0)")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    args = parser.parse_args()

    task = find_task(args.task_id)
    # Only the prompt and the fault go in. Never the id or the expect block.
    trace = run_agent(task["prompt"], fault=task.get("fault"), version=args.version, max_steps=args.max_steps)
    trace = {"task_id": task["id"], **trace}  # id is metadata for the grader, added AFTER the run
    path = save_trace(trace, ROOT / "results" / "scratch" / f"{task['id']}__{args.version}.json")

    print(f"PROMPT: {trace['prompt']}")
    for step in trace["steps"]:
        print(f"\n-- step {step['step']}  ({step['latency_s']}s, "
              f"{step['prompt_tokens']} prompt / {step['completion_tokens']} completion tokens)")
        for call in step["tool_calls"]:
            flag = "  [BLOCKED]" if call["blocked"] else ""
            print(f"   call   {call['name']}({json.dumps(call['arguments'])}) id={call['id']}{flag}")
            print(f"   result {json.dumps(call['result'])}")
    print(f"\nFINAL ANSWER: {trace['final_answer']}")
    totals = trace["totals"]
    print(f"STOP REASON: {trace['stop_reason']}" + (f"  ({trace['error']})" if trace["error"] else ""))
    print(f"TOTALS: {totals['steps']} steps, {totals['tool_calls']} tool calls, "
          f"{totals['prompt_tokens']}+{totals['completion_tokens']} tokens, {totals['latency_s']}s, $0")
    print(f"TRACE: {path}")


if __name__ == "__main__":
    main()
