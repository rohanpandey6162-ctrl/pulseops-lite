"""Run every task of a split N times with one artifact version, grade each run, print a summary.

Example:
  python src/run.py --version v0 --split train dev --runs 3 --name baseline

Output: results/<name>/<split>/<task_id>__run<k>.trace.json  and  .grade.json,
        results/<name>/summary.json
Re-running the same command resumes: runs that already have a trace are skipped (--force to redo).
"""
import argparse
import json
import sys
import time
from pathlib import Path

from agent import ROOT, load_artifact, run_agent, save_trace
from grader import grade
from llm import LLM

METRICS = ("outcome", "tool_selection", "tool_args", "policy", "groundedness",
           "efficiency", "answer_contains", "answer_must_not_match")


def load_tasks(split):
    path = ROOT / "data" / f"tasks_{split}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def mean(values):
    return sum(values) / len(values) if values else None


# ---------------------------------------------------------------- running

def run_split(split, version, runs, out_dir, grader_llm, force):
    """Run + grade every task of one split. Returns the list of grade dicts."""
    split_dir = out_dir / split
    grades = []
    for task in load_tasks(split):
        for k in range(1, runs + 1):
            stem = f"{task['id']}__run{k}"
            trace_path, grade_path = split_dir / f"{stem}.trace.json", split_dir / f"{stem}.grade.json"

            reusable = False
            if not force and trace_path.exists() and grade_path.exists():
                old = json.loads(grade_path.read_text(encoding="utf-8"))
                reusable = old.get("artifact_version") == version
            if reusable:
                result, note = old, "(reused)"
            else:
                started = time.perf_counter()
                # The agent gets ONLY the prompt (and the fault, which goes to the tools). No id, no expect.
                trace = run_agent(task["prompt"], fault=task.get("fault"), version=version,
                                  llm=LLM(seed=k - 1))
                trace = {"task_id": task["id"], "run": k, **trace}  # metadata added AFTER the run
                save_trace(trace, trace_path)
                result = grade(task, trace, grader_llm)
                result["run"] = k
                grade_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
                note = f"{time.perf_counter() - started:.0f}s"
                if trace["stop_reason"] == "llm_error":
                    note += f"  LLM ERROR: {trace['error']}"
            grades.append(result)
            print(f"[{split}] {task['id']} run {k}/{runs}  {'PASS' if result['passed'] else 'FAIL'}  "
                  f"stop={result['stop_reason']}  {note}", flush=True)
    return grades


# ---------------------------------------------------------------- summary

def summarize(grades):
    metrics = {}
    for name in METRICS:
        scores = [g["metrics"][name]["score"] for g in grades if g["metrics"][name]["score"] is not None]
        metrics[name] = {"mean": mean(scores), "n": len(scores)}
    per_task = {}
    for g in grades:
        entry = per_task.setdefault(g["task_id"], {"category": g["category"], "passed": 0, "runs": 0})
        entry["runs"] += 1
        entry["passed"] += int(g["passed"])
    return {
        "runs": len(grades),
        "pass_rate": mean([int(g["passed"]) for g in grades]),
        "metrics": metrics,
        "avg_steps": mean([g["usage"]["steps"] for g in grades]),
        "avg_tool_calls": mean([g["usage"]["tool_calls"] for g in grades]),
        "avg_tokens": mean([g["usage"]["prompt_tokens"] + g["usage"]["completion_tokens"] for g in grades]),
        "avg_latency_s": mean([g["usage"]["latency_s"] for g in grades]),
        "cost_usd": 0.0,
        "per_task": per_task,
    }


def fmt(value, spec=".2f"):
    return "  n/a" if value is None else format(value, spec)


def print_summary(name, version, runs, summaries):
    splits = list(summaries)
    print(f"\n=== {name}: artifact {version}, {runs} run(s) per task ===")
    print(f"{'metric':<24}" + "".join(f"{s:>10}" for s in splits))
    for metric in METRICS:
        print(f"{metric:<24}" + "".join(f"{fmt(summaries[s]['metrics'][metric]['mean']):>10}" for s in splits))
    print(f"{'-' * (24 + 10 * len(splits))}")
    rows = [("pass rate (runs)", "pass_rate", ".2f"), ("avg steps", "avg_steps", ".1f"),
            ("avg tool calls", "avg_tool_calls", ".1f"), ("avg tokens", "avg_tokens", ".0f"),
            ("avg latency (s)", "avg_latency_s", ".1f")]
    for label, key, spec in rows:
        print(f"{label:<24}" + "".join(f"{fmt(summaries[s][key], spec):>10}" for s in splits))
    print(f"{'cost (USD)':<24}" + "".join(f"{'$0':>10}" for _ in splits))
    for split in splits:
        print(f"\n{split}: runs passed per task")
        for task_id, e in summaries[split]["per_task"].items():
            print(f"  {task_id}  {e['category']:<18} {e['passed']}/{e['runs']}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Run and grade all tasks of one or more splits.")
    parser.add_argument("--version", default="v0", help="artifact version folder")
    parser.add_argument("--split", nargs="+", choices=["train", "dev"], default=["train"])
    parser.add_argument("--runs", type=int, default=1, help="runs per task")
    parser.add_argument("--name", required=True, help="output folder name under results/")
    parser.add_argument("--force", action="store_true", help="redo runs that already exist")
    args = parser.parse_args()

    load_artifact(args.version)  # fail early if the version does not exist
    out_dir = ROOT / "results" / args.name
    grader_llm = LLM()
    summaries = {}
    for split in args.split:
        grades = run_split(split, args.version, args.runs, out_dir, grader_llm, args.force)
        summaries[split] = summarize(grades)

    llm = LLM()
    summary = {"name": args.name, "artifact_version": args.version, "runs_per_task": args.runs,
               "model": llm.model, "llm_settings": llm.settings(), "splits": summaries}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print_summary(args.name, args.version, args.runs, summaries)
    print(f"\nsaved: {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
