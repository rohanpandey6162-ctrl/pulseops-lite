"""Write metrics_report.md from the baseline and final summary.json files.

  python src/report.py --baseline results/baseline --final results/final --out metrics_report.md

Every number comes from the summary files; nothing is typed by hand.
"""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METRICS = ("outcome", "tool_selection", "tool_args", "policy", "groundedness",
           "efficiency", "answer_contains", "answer_must_not_match")


def num(value, spec=".2f"):
    return "n/a" if value is None else format(value, spec)


def delta(old, new, spec="+.2f"):
    return "n/a" if old is None or new is None else format(new - old, spec)


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def candidate_rows():
    """One row per artifact version, read from artifacts/CHANGELOG.md: status, train result, review note."""
    path = ROOT / "artifacts" / "CHANGELOG.md"
    if not path.exists():
        return []
    rows = []
    for section in path.read_text(encoding="utf-8").split("\n## ")[1:]:
        head = re.match(r"(v\d+)\s+\S+\s+(\w+)", section)
        if not head:
            continue
        version, status = head.groups()
        result = re.search(r"\*\*Train result[^*]*\*\*:?\s*(.*)", section)
        note = re.search(r">\s*\*\*Review note[^*]*\*\*\s*(.*)", section)
        rows.append([version, status, result.group(1).strip() if result else "n/a (baseline)",
                     note.group(1).strip() if note else ""])
    return rows


def build_report(base, final):
    runs = base["runs_per_task"]
    llm = final["llm_settings"]
    out = ["# PulseOps Lite: metrics report", ""]

    rows = candidate_rows()
    if rows:
        out += ["## Artifact versions (from artifacts/CHANGELOG.md)", "",
                table(["Version", "Status", "Train result (score, pass rate)", "Review note"], rows), "",
                "SUPERSEDED versions raised the train score but were judged overfitting after review. "
                "Only the final version is compared against the baseline below.", ""]

    out += ["## Setup", "", table(["", "Baseline", "Final"], [
        ["Artifact version", base["artifact_version"], final["artifact_version"]],
        ["Model", base["model"], final["model"]],
        ["Runs per task", base["runs_per_task"], final["runs_per_task"]],
        ["Temperature", base["llm_settings"]["temperature"], llm["temperature"]],
        ["Seed", "run index (0, 1, 2, ...)", "run index (0, 1, 2, ...)"],
        ["Cost", "$0 (local Ollama)", "$0 (local Ollama)"],
    ]), ""]

    for split in ("train", "dev"):
        b, f = base["splits"][split], final["splits"][split]
        note = ("Used by the improvement loop." if split == "train"
                else "Measurement only. Never used to improve the artifact.")
        out += [f"## {split.capitalize()} split", "", f"_{note}_ Runs scored: {b['runs']} baseline, {f['runs']} final.", ""]

        rows = [[m, num(b["metrics"][m]["mean"]), num(f["metrics"][m]["mean"]),
                 delta(b["metrics"][m]["mean"], f["metrics"][m]["mean"]),
                 f"{b['metrics'][m]['n']} / {f['metrics'][m]['n']}"] for m in METRICS]
        rows.append(["**pass rate (all checks, per run)**", num(b["pass_rate"]), num(f["pass_rate"]),
                     delta(b["pass_rate"], f["pass_rate"]), f"{b['runs']} / {f['runs']}"])
        out += [table(["Metric (mean score 0-1)", "Baseline", "Final", "Change", "Runs scored (base / final)"], rows), ""]
        out += ["`n/a` means the metric did not apply to any task in this split. "
                "The pass rate counts a run as passed only if every applicable metric except efficiency scored 1.0.", ""]

        usage = [
            ["Avg steps per run", num(b["avg_steps"], ".1f"), num(f["avg_steps"], ".1f")],
            ["Avg tool calls per run", num(b["avg_tool_calls"], ".1f"), num(f["avg_tool_calls"], ".1f")],
            ["Avg tokens per run (prompt + completion)", num(b["avg_tokens"], ".0f"), num(f["avg_tokens"], ".0f")],
            ["Total tokens", num(b["avg_tokens"] * b["runs"], ",.0f"), num(f["avg_tokens"] * f["runs"], ",.0f")],
            ["Avg latency per run (s)", num(b["avg_latency_s"], ".1f"), num(f["avg_latency_s"], ".1f")],
            ["Total latency (min)", num(b["avg_latency_s"] * b["runs"] / 60, ".1f"), num(f["avg_latency_s"] * f["runs"] / 60, ".1f")],
            ["Cost (USD)", "$0", "$0"],
        ]
        out += ["### Usage", "", table(["", "Baseline", "Final"], usage), ""]

        task_rows = []
        for task_id, e in b["per_task"].items():
            fe = f["per_task"].get(task_id, {"passed": 0, "runs": 0})
            task_rows.append([task_id, e["category"], f"{e['passed']}/{e['runs']}", f"{fe['passed']}/{fe['runs']}"])
        out += ["### Runs passed per task", "", table(["Task", "Category", "Baseline", "Final"], task_rows), ""]

    out += ["## Caveats", "",
            "- Temperature is 0, so the runs of one task are often nearly identical. Several runs per task mostly check "
            "for flakiness; they are not independent samples.",
            "- The grader's outcome classification and critique use the same 7B model as the agent, so they can be wrong. "
            "The other metrics are rule-based.",
            "- Groundedness is a strict string check: a correct number the agent derived (for example a count) can be flagged.",
            "- The dev split has only 6 tasks, so one task changes a rate by about 17 points.",
            "- Local token counts and latency depend on this machine (CPU only), so compare baseline and final, not absolute speed.",
            ""]
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description="Write metrics_report.md.")
    parser.add_argument("--baseline", default="results/baseline")
    parser.add_argument("--final", default="results/final")
    parser.add_argument("--out", default="metrics_report.md")
    args = parser.parse_args()
    base = json.loads((ROOT / args.baseline / "summary.json").read_text(encoding="utf-8"))
    final = json.loads((ROOT / args.final / "summary.json").read_text(encoding="utf-8"))
    path = ROOT / args.out
    path.write_text(build_report(base, final), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
