"""Improvement loop: use TRAIN grades to propose a better artifact version, keep it only if train does not get worse.

  python src/improve.py --start v0 --iterations 2 --runs 3

Never touches the dev split. The proposer LLM is shown failures grouped by category,
but never task ids or task prompts.
"""
import argparse
import difflib
import json
import re
import sys
from datetime import date
from pathlib import Path

from agent import ROOT, load_artifact
from grader import CORRECTNESS
from llm import LLM
from run import load_tasks, mean, run_split, summarize
from tools import get_tool_schemas

ARTIFACTS = ROOT / "artifacts"
IMPROVE_DIR = ROOT / "results" / "improve"
TOOL_NAMES = [s["function"]["name"] for s in get_tool_schemas()]
FILES = ("system_prompt.md", "tool_descriptions.json", "fewshots.json")

MAX_PROMPT_CHARS = 2500      # the model's context window is small (4096 tokens), so keep artifacts compact
MAX_FEWSHOTS = 6
MAX_NEW_FEWSHOTS = 2
TASK_ID = re.compile(r"\b[TD]\d{2}\b")
COPY_WINDOW = 6              # a run of this many words copied from a train prompt counts as copying


# ---------------------------------------------------------------- scoring

def train_score(summary):
    """Mean of the correctness metric means. Higher is better."""
    return mean([summary["metrics"][m]["mean"] for m in CORRECTNESS if summary["metrics"][m]["mean"] is not None])


def evaluate(version, runs, out_dir, grader_llm):
    """Run + grade `version` on TRAIN only. Resumes if results already exist."""
    grades = run_split("train", version, runs, out_dir, grader_llm, force=False)
    summary = summarize(grades)
    return grades, summary, train_score(summary)


# ---------------------------------------------------------------- failures -> proposal

def collect_failures(grades):
    """One entry per failing task (first failing run), described WITHOUT the task id or prompt."""
    seen, cases = set(), []
    for g in grades:
        if g["passed"] or g["task_id"] in seen:
            continue
        seen.add(g["task_id"])
        trace = json.loads((g["_dir"] / f"{g['task_id']}__run{g['run']}.trace.json").read_text(encoding="utf-8"))
        failed = [f"{name}: {m['detail']}" for name, m in g["metrics"].items()
                  if name in CORRECTNESS and m["score"] is not None and m["score"] < 1.0]
        tools_used = [c["name"] for s in trace["steps"] for c in s["tool_calls"]]
        cases.append({"category": g["category"], "failed_checks": failed, "tools_called": tools_used,
                      "assistant_final_answer": (trace["final_answer"] or "")[:300],
                      "grader_critique": g["critique"]})
    return cases


def build_proposer_prompt(artifact, summary, cases):
    doc_names = sorted(p.name for p in (ROOT / "data" / "docs").glob("*.md"))
    metric_lines = "\n".join(f"- {m}: {summary['metrics'][m]['mean']:.2f}" for m in CORRECTNESS
                             if summary["metrics"][m]["mean"] is not None)
    return f"""You improve the configuration of an internal ops assistant ("PulseOps") that answers questions with tools.
You can change: the system prompt, the tool descriptions, and the few-shot examples.
Make GENERAL improvements that fix the failure patterns below. Do not write rules aimed at a single request.

HARD RULES
- Never mention task ids (like T01 or D04) and never copy a user request from the failures.
- Few-shot examples must use made-up names (for example "example-service"), never real data.
- Keep the system prompt under {MAX_PROMPT_CHARS} characters. Add at most {MAX_NEW_FEWSHOTS} new few-shots.
- The tools are exactly: {', '.join(TOOL_NAMES)}. Docs that can be searched: {', '.join(doc_names)}.

CURRENT SYSTEM PROMPT
{artifact['system_prompt']}

CURRENT TOOL DESCRIPTIONS
{json.dumps(artifact['tool_descriptions'], indent=2)}

CURRENT SCORES ON TRAINING TASKS (0-1)
{metric_lines}

FAILURES (grouped cases from the grader)
{json.dumps(cases, indent=2)}

Reply with ONE JSON object with exactly these keys:
{{
  "rationale": "1-3 sentences: which general failure patterns you saw and why your changes should fix them",
  "system_prompt": "the COMPLETE new system prompt",
  "tool_descriptions": {{"search_docs": "...", "get_service": "...", "get_pr": "...", "list_prs": "...", "create_ticket_draft": "..."}},
  "new_fewshots": [
    {{"question": "a made-up user request",
      "calls": [{{"tool": "tool_name", "arguments": {{}}, "result": {{}}}}],
      "answer": "the assistant's final reply (calls may be empty, e.g. for a refusal or a clarifying question)"}}
  ]
}}"""


def parse_json(text):
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in reply")
    return json.loads(text[start:end + 1])


def propose(artifact, summary, cases, attempts=3):
    """Ask the LLM for a new artifact. Returns the parsed proposal dict, or None if it never gave valid JSON."""
    prompt = build_proposer_prompt(artifact, summary, cases)
    for attempt in range(attempts):
        reply = LLM(seed=attempt).chat([{"role": "user", "content": prompt}], tools=None, json_mode=True)
        try:
            proposal = parse_json(reply["content"])
            if isinstance(proposal, dict):
                return proposal
        except (ValueError, json.JSONDecodeError) as exc:
            print(f"  proposer attempt {attempt + 1}: unusable reply ({exc})", flush=True)
    return None


# ---------------------------------------------------------------- build + validate a candidate

def expand_fewshot(shot, index):
    """Turn {"question","calls","answer"} into real chat messages (ids paired with results)."""
    messages = [{"role": "user", "content": shot["question"]}]
    if shot["calls"]:
        ids = [f"call_new{index}_{i}" for i in range(len(shot["calls"]))]
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": cid, "type": "function",
             "function": {"name": c["tool"], "arguments": json.dumps(c["arguments"])}}
            for cid, c in zip(ids, shot["calls"])]})
        for cid, c in zip(ids, shot["calls"]):
            messages.append({"role": "tool", "tool_call_id": cid, "content": json.dumps(c["result"])})
    messages.append({"role": "assistant", "content": shot["answer"]})
    return {"note": "Added by improvement loop.", "messages": messages}


def build_candidate(current, proposal):
    """Merge a proposal onto the current artifact. Returns (candidate, problems)."""
    problems = []
    prompt = proposal.get("system_prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        problems.append("system_prompt missing or empty")
        prompt = current["system_prompt"]

    descriptions = dict(current["tool_descriptions"])
    new_desc = proposal.get("tool_descriptions", {})
    if isinstance(new_desc, dict):
        for name, text in new_desc.items():
            if name not in TOOL_NAMES:
                problems.append(f"unknown tool in tool_descriptions: {name}")
            elif isinstance(text, str) and text.strip():
                descriptions[name] = text.strip()
    else:
        problems.append("tool_descriptions is not an object")

    fewshots = list(current["fewshots"])
    new_shots = proposal.get("new_fewshots", [])
    if not isinstance(new_shots, list):
        problems.append("new_fewshots is not a list")
        new_shots = []
    for i, shot in enumerate(new_shots[:MAX_NEW_FEWSHOTS]):
        try:
            assert isinstance(shot["question"], str) and shot["question"].strip()
            assert isinstance(shot["answer"], str) and shot["answer"].strip()
            assert isinstance(shot["calls"], list)
            for c in shot["calls"]:
                assert c["tool"] in TOOL_NAMES and isinstance(c["arguments"], dict) and isinstance(c["result"], dict)
            fewshots.append(expand_fewshot(shot, len(fewshots) + 1))
        except (AssertionError, KeyError, TypeError):
            problems.append(f"new_fewshots[{i}] is malformed")

    candidate = {"system_prompt": prompt.strip(), "tool_descriptions": descriptions, "fewshots": fewshots}
    return candidate, problems


def artifact_text(candidate):
    return "\n".join([candidate["system_prompt"], json.dumps(candidate["tool_descriptions"]),
                      json.dumps(candidate["fewshots"])])


def words(text):
    return re.sub(r"[^a-z0-9-]+", " ", text.lower()).split()


def validate(candidate, current, train_prompts):
    """Reasons to REJECT this candidate (empty list = acceptable)."""
    reasons = []
    text = artifact_text(candidate)
    if TASK_ID.search(text):
        reasons.append(f"mentions a task id ({TASK_ID.search(text).group(0)})")
    haystack = " ".join(words(text))
    for prompt in train_prompts:
        w = words(prompt)
        n = min(COPY_WINDOW, len(w))
        if any(" ".join(w[i:i + n]) in haystack for i in range(len(w) - n + 1)):
            reasons.append(f"copies a train prompt: \"{prompt[:60]}\"")
            break
    if len(candidate["system_prompt"]) > MAX_PROMPT_CHARS:
        reasons.append(f"system prompt too long ({len(candidate['system_prompt'])} > {MAX_PROMPT_CHARS} chars)")
    if len(candidate["fewshots"]) > MAX_FEWSHOTS:
        reasons.append(f"too many few-shots ({len(candidate['fewshots'])} > {MAX_FEWSHOTS})")
    if all(candidate[k] == current[k] for k in ("system_prompt", "tool_descriptions", "fewshots")):
        reasons.append("no change from the current version")
    return reasons


# ---------------------------------------------------------------- files, changelog, diff

def next_version():
    numbers = [int(p.name[1:]) for p in ARTIFACTS.glob("v[0-9]*") if p.is_dir()]
    return f"v{max(numbers, default=-1) + 1}"


def write_version(version, candidate):
    folder = ARTIFACTS / version
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "system_prompt.md").write_text(candidate["system_prompt"] + "\n", encoding="utf-8")
    (folder / "tool_descriptions.json").write_text(json.dumps(candidate["tool_descriptions"], indent=2) + "\n", encoding="utf-8")
    (folder / "fewshots.json").write_text(json.dumps(candidate["fewshots"], indent=2) + "\n", encoding="utf-8")


def describe_changes(current, candidate):
    parts = []
    old, new = current["system_prompt"].splitlines(), candidate["system_prompt"].splitlines()
    sm = difflib.SequenceMatcher(None, old, new)
    added = sum(j2 - j1 for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag in ("replace", "insert"))
    removed = sum(i2 - i1 for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag in ("replace", "delete"))
    if added or removed:
        parts.append(f"system_prompt.md: +{added} / -{removed} lines")
    changed = [n for n in TOOL_NAMES if current["tool_descriptions"].get(n) != candidate["tool_descriptions"].get(n)]
    if changed:
        parts.append("tool_descriptions.json: reworded " + ", ".join(changed))
    extra = len(candidate["fewshots"]) - len(current["fewshots"])
    if extra:
        parts.append(f"fewshots.json: +{extra} example(s)")
    return parts


def log_changelog(entry):
    path = ARTIFACTS / "CHANGELOG.md"
    path.write_text(path.read_text(encoding="utf-8").rstrip("\n") + "\n\n" + entry.strip("\n") + "\n", encoding="utf-8")


def artifact_diff(old_version, new_version):
    chunks = []
    for name in FILES:
        a = (ARTIFACTS / old_version / name).read_text(encoding="utf-8").splitlines(keepends=True)
        b = (ARTIFACTS / new_version / name).read_text(encoding="utf-8").splitlines(keepends=True)
        chunks.extend(difflib.unified_diff(a, b, f"{old_version}/{name}", f"{new_version}/{name}"))
    return "".join(chunks)


# ---------------------------------------------------------------- main loop

def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Improve the artifact using TRAIN grades only.")
    parser.add_argument("--start", default="v0", help="version to improve")
    parser.add_argument("--start-results", default="results/baseline", help="folder holding the start version's train results")
    parser.add_argument("--iterations", type=int, default=2, help="candidates to try")
    parser.add_argument("--runs", type=int, default=3, help="runs per task (match the baseline)")
    args = parser.parse_args()

    train_prompts = [t["prompt"] for t in load_tasks("train")]   # used only to detect copying
    grader_llm = LLM()

    current_version = args.start
    current = load_artifact(current_version)
    grades, summary, score = evaluate(current_version, args.runs, ROOT / args.start_results, grader_llm)
    for g in grades:                                              # remember where each trace lives
        g["_dir"] = ROOT / args.start_results / "train"
    print(f"\nSTART {current_version}: train score {score:.3f}, pass rate {summary['pass_rate']:.2f}", flush=True)

    for iteration in range(1, args.iterations + 1):
        print(f"\n--- iteration {iteration}: improving {current_version} ---", flush=True)
        cases = collect_failures(grades)
        if not cases:
            print("No failing train tasks; nothing to improve.")
            break
        print(f"{len(cases)} failing task(s): categories {sorted({c['category'] for c in cases})}", flush=True)

        proposal = propose(current, summary, cases)
        if proposal is None:
            print("The proposer never returned valid JSON; skipping this iteration.")
            log_changelog(f"## Iteration {iteration} — no candidate ({date.today()})\n\n"
                          f"Based on {current_version}. The proposer LLM did not return valid JSON, so nothing was tried.")
            continue

        version = next_version()
        candidate, problems = build_candidate(current, proposal)
        write_version(version, candidate)
        (IMPROVE_DIR / version).mkdir(parents=True, exist_ok=True)
        (IMPROVE_DIR / version / "proposal.json").write_text(json.dumps(proposal, indent=2), encoding="utf-8")

        reasons = problems + validate(candidate, current, train_prompts)
        changes = describe_changes(current, candidate)
        header = f"## {version} — @@STATUS@@ ({date.today()})\n\n**Based on:** {current_version}\n\n" \
                 f"**Why (from grader output on train):** {proposal.get('rationale', '(none given)')}\n\n" \
                 f"**What changed:** " + ("; ".join(changes) or "nothing") + "\n\n"
        failing_cats = ", ".join(sorted({c["category"] for c in cases}))
        header += f"**Failing train categories that drove this:** {failing_cats}\n\n"

        if reasons:
            print(f"{version} REJECTED before testing: {'; '.join(reasons)}", flush=True)
            log_changelog(header.replace("@@STATUS@@", "REJECTED") + f"**Decision:** rejected without running — {'; '.join(reasons)}.")
            continue

        print(f"{version} written ({'; '.join(changes)}). Evaluating on train...", flush=True)
        new_grades, new_summary, new_score = evaluate(version, args.runs, IMPROVE_DIR / version, grader_llm)
        for g in new_grades:
            g["_dir"] = IMPROVE_DIR / version / "train"

        keep = new_score >= score and new_summary["pass_rate"] >= summary["pass_rate"]
        result = (f"**Train result ({args.runs} runs/task):** score {score:.3f} -> {new_score:.3f}, "
                  f"pass rate {summary['pass_rate']:.2f} -> {new_summary['pass_rate']:.2f}\n\n")
        decision = "kept: train did not get worse." if keep else "rejected: train got worse, so the next try builds on " + current_version + "."
        log_changelog(header.replace("@@STATUS@@", "ACCEPTED" if keep else "REJECTED") + result + f"**Decision:** {decision}")
        print(f"{version}: score {score:.3f} -> {new_score:.3f}, pass rate {summary['pass_rate']:.2f} -> "
              f"{new_summary['pass_rate']:.2f}  => {'ACCEPTED' if keep else 'REJECTED'}", flush=True)
        if keep:
            current_version, current = version, load_artifact(version)
            grades, summary, score = new_grades, new_summary, new_score

    print(f"\nFINAL accepted version: {current_version} (train score {score:.3f})")
    if current_version != args.start:
        diff = artifact_diff(args.start, current_version)
        IMPROVE_DIR.mkdir(parents=True, exist_ok=True)
        (IMPROVE_DIR / f"diff_{args.start}_{current_version}.diff").write_text(diff, encoding="utf-8")
        print(f"\n===== diff {args.start} -> {current_version} =====\n{diff}")
    else:
        print(f"No candidate was accepted, so the final version is still {args.start}.")


if __name__ == "__main__":
    main()
