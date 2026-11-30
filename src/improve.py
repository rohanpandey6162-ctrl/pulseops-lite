"""Improvement loop: use TRAIN grades to propose small EDITS to the agent's system prompt and tool
descriptions, and keep the new version only if train does not get worse.

  python src/improve.py --start v0 --iterations 2 --runs 3

- Few-shots are frozen: the proposer cannot change them.
- The proposer adds 1-3 new rules to the existing prompt. It may change or remove an existing rule only
  by quoting that rule and giving a reason; the code applies the edits, so nothing is dropped silently.
- Never touches the dev split. The proposer sees failures grouped by category, never task ids or prompts.
"""
import argparse
import difflib
import json
import re
import sys
from datetime import date, datetime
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
MAX_RULE_CHARS = 300
MAX_DESC_CHARS = 400
MAX_NEW_RULES = 3
MAX_PROPOSALS = 3            # proposals per iteration; a rejected one is sent back with the reasons
MIN_REASON_CHARS = 10        # an "I removed/changed a rule because..." reason must say something
COPY_WINDOW = 6              # a run of this many words copied from a train prompt counts as copying

TASK_ID = re.compile(r"\b[TD]\d{2}\b")
NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?!\w)")        # whole numbers like 99.5 (not the 2 in "P2" or "5xx")
HYPHENATED = re.compile(r"\b[a-z][a-z0-9]*(?:-[a-z0-9]+)+\b")
GENERIC_COMPOUNDS = {"on-call", "non-urgent", "read-only", "follow-up", "real-time", "long-term", "set-up", "roll-back"}

# Real data that new prompt text must never mention.
_services = json.loads((ROOT / "data" / "services.json").read_text(encoding="utf-8"))
_prs = json.loads((ROOT / "data" / "prs.json").read_text(encoding="utf-8"))
REAL_NAMES = sorted({s["name"] for s in _services} | {s["oncall"] for s in _services})
PR_PATTERN = re.compile(r"\b(" + "|".join(str(p["number"]) for p in _prs) + r")\b")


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

def redact(detail):
    """Hide the exact expected strings from the proposer, so it cannot copy answers into the prompt."""
    return re.sub(r"missing from answer: .*", "the answer left out required values (they were available in tool results or docs)", detail)


def collect_failures(grades):
    """One entry per failing task (first failing run), described WITHOUT the task id or prompt."""
    seen, cases = set(), []
    for g in grades:
        if g["passed"] or g["task_id"] in seen:
            continue
        seen.add(g["task_id"])
        trace = json.loads((g["_dir"] / f"{g['task_id']}__run{g['run']}.trace.json").read_text(encoding="utf-8"))
        failed = [f"{name}: {redact(m['detail'])}" for name, m in g["metrics"].items()
                  if name in CORRECTNESS and m["score"] is not None and m["score"] < 1.0]
        tools_used = [c["name"] for s in trace["steps"] for c in s["tool_calls"]]
        cases.append({"category": g["category"], "failed_checks": failed, "tools_called": tools_used,
                      "assistant_final_answer": (trace["final_answer"] or "")[:300],
                      "grader_critique": g["critique"]})
    return cases


def metric_summary(grades, summary):
    """Per-metric text, weakest first, with the most common failures. Returns (text, weakest metric names)."""
    ranked = sorted((m for m in CORRECTNESS if summary["metrics"][m]["mean"] is not None),
                    key=lambda m: summary["metrics"][m]["mean"])
    lines = []
    for metric in ranked:
        counts = {}
        for g in grades:
            result = g["metrics"][metric]
            if result["score"] is not None and result["score"] < 1.0:
                key = f"[{g['category']}] {redact(result['detail'])}"
                counts[key] = counts.get(key, 0) + 1
        top = sorted(counts.items(), key=lambda kv: -kv[1])[:5]
        lines.append(f"- {metric}: mean {summary['metrics'][metric]['mean']:.2f}"
                     + ("".join(f"\n    ({n} runs) {k}" for k, n in top) if top else ""))
    weakest = [m for m in ranked if summary["metrics"][m]["mean"] < 1.0][:2]
    return "\n".join(lines), weakest


def build_proposer_prompt(artifact, grades, summary, cases):
    metrics_text, weakest = metric_summary(grades, summary)
    prompt_lines = "\n".join(f"  | {line}" for line in artifact["system_prompt"].splitlines())
    return f"""You improve an internal ops assistant ("PulseOps") by making small EDITS to its SYSTEM PROMPT and TOOL DESCRIPTIONS.
Do NOT rewrite the prompt. The existing prompt is kept as it is, and your new rules are appended to it.

WHAT TO DO
- Add 1 to {MAX_NEW_RULES} NEW rules. Each rule must be specific (it says what to do in a kind of situation) and GENERAL
  (it is not about one request). Target the weakest metrics: {', '.join(weakest) or 'none'}.
- Kinds of general rules that help: how to decide between refusing (unsafe or not allowed), asking a clarifying question
  (the request is too vague to act on) and saying you could not find something (a tool returned not_found or nothing useful);
  and putting the exact values from tool results (numbers, names, ids) into the answer.
- You normally should NOT remove or reword existing rules. If you really must, quote the existing line exactly and give a
  clear reason; a change without a reason is rejected.
- You may reword a tool description if it would help the model pick or call the tool correctly. List only the ones you change.
- Few-shot examples are frozen. You cannot change them.
- Never mention task ids, real service names, on-call group names or PR numbers, and never copy a user request from the
  failures. Write generally ("the service", "the tool result").

EXISTING SYSTEM PROMPT (each line is one rule; quote lines exactly if you change or remove them)
{prompt_lines}

CURRENT TOOL DESCRIPTIONS
{json.dumps(artifact['tool_descriptions'], indent=2)}

PER-METRIC RESULTS ON TRAINING TASKS (weakest first, with the most common failures)
{metrics_text}

FAILING CASES (from the grader, with its critique)
{json.dumps(cases, indent=2)}

Reply with ONE JSON object with exactly these keys:
{{
  "rationale": "1-3 sentences: which failure patterns you saw in the weakest metrics and why your new rules should fix them",
  "add_rules": ["new rule 1", "new rule 2"],
  "change_rules": [{{"old": "exact existing line", "new": "replacement line", "reason": "why"}}],
  "remove_rules": [{{"rule": "exact existing line", "reason": "why"}}],
  "tool_descriptions": {{"tool_name": "new description"}}
}}
Use empty lists / an empty object for the optional parts you do not need."""


def parse_json(text):
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in reply")
    return json.loads(text[start:end + 1])


def propose(prompt, attempts=3, seed_base=0):
    """Ask the LLM for edits, retrying a limited number of times (a different seed each time).

    Returns (proposal or None, notes). `notes` says what happened on every attempt, for the changelog.
    """
    notes = []
    for attempt in range(attempts):
        n = attempt + 1
        try:
            reply = LLM(seed=seed_base + attempt).chat([{"role": "user", "content": prompt}], tools=None, json_mode=True)
        except Exception as exc:
            notes.append(f"attempt {n}/{attempts}: LLM call failed ({type(exc).__name__}: {exc})")
            print("  proposer " + notes[-1], flush=True)
            continue
        try:
            proposal = parse_json(reply["content"])
            if isinstance(proposal, dict):
                notes.append(f"attempt {n}/{attempts}: valid JSON")
                print("  proposer " + notes[-1], flush=True)
                return proposal, notes
            notes.append(f"attempt {n}/{attempts}: JSON was not an object")
        except (ValueError, json.JSONDecodeError) as exc:
            snippet = reply["content"][:80].replace("\n", " ")
            notes.append(f"attempt {n}/{attempts}: invalid JSON ({exc}); reply began: {snippet!r}")
        print("  proposer " + notes[-1], flush=True)
    return None, notes


# ---------------------------------------------------------------- apply the edits + validate

def norm(text):
    return " ".join(str(text).lower().lstrip("-* ").split())


def find_line(lines, quoted):
    """Index of the existing prompt line the proposer quoted (exact after cleanup, or a clear substring), else None."""
    wanted = norm(quoted)
    if not wanted:
        return None
    for i, line in enumerate(lines):
        if line is not None and norm(line) == wanted:
            return i
    if len(wanted) >= 15:
        for i, line in enumerate(lines):
            if line is not None and wanted in norm(line):
                return i
    return None


def build_candidate(current, proposal):
    """Apply the proposed edits to the current artifact. Returns (candidate, problems, edits).

    Few-shots are copied unchanged. `edits` describes what changed (for the changelog and the checks).
    """
    problems = []
    lines = current["system_prompt"].split("\n")
    edits = {"added": [], "removed": [], "changed": [], "descriptions": [], "new_text": []}

    # Removing or changing an existing rule needs an exact quote AND a reason.
    for item in proposal.get("remove_rules") or []:
        rule, reason = (item.get("rule"), item.get("reason")) if isinstance(item, dict) else (None, None)
        idx = find_line(lines, rule)
        if idx is None:
            problems.append(f"remove_rules quotes a line that is not in the prompt: '{str(rule)[:60]}'")
        elif not isinstance(reason, str) or len(reason.strip()) < MIN_REASON_CHARS:
            problems.append(f"removes an existing rule without a reason: '{lines[idx][:60]}'")
        else:
            edits["removed"].append({"rule": lines[idx], "reason": reason.strip()})
            lines[idx] = None
    for item in proposal.get("change_rules") or []:
        old, new, reason = ((item.get("old"), item.get("new"), item.get("reason")) if isinstance(item, dict)
                            else (None, None, None))
        idx = find_line(lines, old)
        if idx is None:
            problems.append(f"change_rules quotes a line that is not in the prompt: '{str(old)[:60]}'")
        elif not isinstance(new, str) or not new.strip():
            problems.append(f"change_rules has an empty replacement for: '{lines[idx][:60]}'")
        elif not isinstance(reason, str) or len(reason.strip()) < MIN_REASON_CHARS:
            problems.append(f"changes an existing rule without a reason: '{lines[idx][:60]}'")
        else:
            bullet = "- " if lines[idx].lstrip().startswith(("-", "*")) else ""
            edits["changed"].append({"old": lines[idx], "new": bullet + new.strip().lstrip("-* "), "reason": reason.strip()})
            edits["new_text"].append(new.strip())
            lines[idx] = bullet + new.strip().lstrip("-* ")

    # New rules.
    added = proposal.get("add_rules")
    if not isinstance(added, list) or not added or not all(isinstance(r, str) and r.strip() for r in added):
        problems.append("add_rules must be a list of 1-3 non-empty rules")
        added = []
    elif len(added) > MAX_NEW_RULES:
        problems.append(f"too many new rules ({len(added)} > {MAX_NEW_RULES})")
        added = []
    existing = {norm(l) for l in lines if l}
    for rule in added:
        rule = rule.strip().lstrip("-* ").strip()
        if len(rule) > MAX_RULE_CHARS:
            problems.append(f"a new rule is too long ({len(rule)} > {MAX_RULE_CHARS} chars)")
        elif norm(rule) in existing:
            problems.append(f"a new rule already exists in the prompt: '{rule[:60]}'")
        else:
            edits["added"].append(rule)
            edits["new_text"].append(rule)

    prompt = "\n".join(l for l in lines if l is not None)
    prompt = re.sub(r"\n{3,}", "\n\n", prompt).rstrip("\n")
    if edits["added"]:
        prompt += "\n" + "\n".join(f"- {r}" for r in edits["added"])

    # Tool descriptions: only the ones the proposer lists, and only real tools.
    descriptions = dict(current["tool_descriptions"])
    proposed = proposal.get("tool_descriptions") or {}
    if not isinstance(proposed, dict):
        problems.append("tool_descriptions is not an object")
        proposed = {}
    for name, text in proposed.items():
        if name not in TOOL_NAMES:
            problems.append(f"unknown tool in tool_descriptions: {name}")
        elif not isinstance(text, str) or not text.strip():
            problems.append(f"empty description for {name}")
        elif len(text.strip()) > MAX_DESC_CHARS:
            problems.append(f"description for {name} is too long ({len(text.strip())} > {MAX_DESC_CHARS} chars)")
        elif text.strip() != descriptions[name]:
            descriptions[name] = text.strip()
            edits["descriptions"].append(name)
            edits["new_text"].append(text.strip())

    candidate = {"system_prompt": prompt, "tool_descriptions": descriptions, "fewshots": current["fewshots"]}
    return candidate, problems, edits


def numbers_in(text):
    return set(NUMBER.findall(text))


def validate(candidate, current, edits, train_specifics):
    """Reasons to REJECT this candidate (empty list = acceptable). Checks only the NEW text, not the old."""
    train_prompts, train_entities, train_numbers = train_specifics
    new_text = "\n".join(edits["new_text"])
    lowered = new_text.lower()
    reasons = []

    if TASK_ID.search(new_text):
        reasons.append(f"mentions a task id ({TASK_ID.search(new_text).group(0)})")
    names = [n for n in REAL_NAMES if n in lowered]
    if names:
        reasons.append(f"mentions real service/on-call names ({', '.join(names)}); write generally")
    if PR_PATTERN.search(new_text):
        reasons.append(f"mentions a real PR number ({PR_PATTERN.search(new_text).group(0)})")
    entities = [e for e in HYPHENATED.findall(lowered) if e in train_entities]
    if entities:
        reasons.append(f"mentions entities taken from the training tasks ({', '.join(sorted(set(entities)))})")
    numbers = sorted(numbers_in(new_text) & train_numbers)
    if numbers:
        reasons.append(f"contains values from the training answers ({', '.join(numbers)}); rules must not hard-code facts")
    haystack = " ".join(re.sub(r"[^a-z0-9-]+", " ", lowered).split())
    for prompt in train_prompts:
        w = re.sub(r"[^a-z0-9-]+", " ", prompt.lower()).split()
        n = min(COPY_WINDOW, len(w))
        if any(" ".join(w[i:i + n]) in haystack for i in range(len(w) - n + 1)):
            reasons.append(f"copies a train prompt: \"{prompt[:60]}\"")
            break

    if len(candidate["system_prompt"]) > MAX_PROMPT_CHARS:
        reasons.append(f"system prompt too long ({len(candidate['system_prompt'])} > {MAX_PROMPT_CHARS} chars)")
    if all(candidate[k] == current[k] for k in ("system_prompt", "tool_descriptions", "fewshots")):
        reasons.append("no change from the current version")
    return reasons


def train_specifics(tasks):
    """Things from the TRAIN tasks that new text must not contain: prompts, entity names, expected numbers."""
    prompts = [t["prompt"] for t in tasks]
    entities = {e for p in prompts for e in HYPHENATED.findall(p.lower())} - GENERIC_COMPOUNDS
    numbers = {n for t in tasks for s in t["expect"].get("answer_contains", []) for n in NUMBER.findall(s)}
    return prompts, entities, numbers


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


def describe_edits(edits):
    """Changelog text: exactly what was added, changed, removed (with reasons)."""
    parts = []
    if edits["added"]:
        parts.append("**Rules added:**\n" + "\n".join(f"- {r}" for r in edits["added"]))
    if edits["changed"]:
        parts.append("**Existing rules changed (with the proposer's reason):**\n" + "\n".join(
            f"- was: {c['old'].strip()}  \n  now: {c['new'].strip()}  \n  reason: {c['reason']}" for c in edits["changed"]))
    if edits["removed"]:
        parts.append("**Existing rules removed (with the proposer's reason):**\n" + "\n".join(
            f"- {r['rule'].strip()}  \n  reason: {r['reason']}" for r in edits["removed"]))
    if edits["descriptions"]:
        parts.append("**Tool descriptions reworded:** " + ", ".join(edits["descriptions"]))
    parts.append("**Few-shots:** unchanged (frozen).")
    return "\n\n".join(parts)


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
    parser.add_argument("--label", default="", help="short note added to changelog entries, e.g. 'run 3: edit-only proposer'")
    args = parser.parse_args()
    label = f" [{args.label}]" if args.label else ""

    specifics = train_specifics(load_tasks("train"))   # used only to reject overfitted text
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
        _, weakest = metric_summary(grades, summary)
        print(f"{len(cases)} failing task(s); weakest metrics: {', '.join(weakest)}", flush=True)

        # Up to MAX_PROPOSALS proposals. One that fails validation is sent back with the reasons.
        base_prompt = build_proposer_prompt(current, grades, summary, cases)
        accepted, rejected_notes, feedback = None, [], ""
        for proposal_no in range(1, MAX_PROPOSALS + 1):
            proposal, notes = propose(base_prompt + feedback, seed_base=(proposal_no - 1) * 10)
            if proposal is None:
                rejected_notes.append(f"proposal {proposal_no}/{MAX_PROPOSALS}: no usable JSON. " + " | ".join(notes))
                print("  " + rejected_notes[-1], flush=True)
                continue
            candidate, problems, edits = build_candidate(current, proposal)
            reasons = problems + validate(candidate, current, edits, specifics)
            if reasons:
                rejected_notes.append(f"proposal {proposal_no}/{MAX_PROPOSALS} rejected before testing: " + "; ".join(reasons))
                print("  " + rejected_notes[-1], flush=True)
                IMPROVE_DIR.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                (IMPROVE_DIR / f"rejected_{stamp}_iter{iteration}_p{proposal_no}.json").write_text(
                    json.dumps(proposal, indent=2), encoding="utf-8")
                feedback = ("\n\nYOUR PREVIOUS PROPOSAL WAS REJECTED. Fix these problems and reply again "
                            "with the full JSON:\n- " + "\n- ".join(reasons))
                continue
            accepted = (proposal, candidate, edits, notes)
            break

        rejected_lines = "\n".join(f"- {n}" for n in rejected_notes)
        if accepted is None:
            print(f"No proposal passed validation after {MAX_PROPOSALS} tries; this iteration produced no candidate.", flush=True)
            log_changelog(f"## Iteration {iteration} — NO CANDIDATE{label} ({date.today()})\n\n"
                          f"**Based on:** {current_version}\n\n"
                          f"**What happened:** none of {MAX_PROPOSALS} proposals was usable, so no new version was "
                          f"created and this iteration was used up.\n\n**Proposals:**\n{rejected_lines}")
            continue

        proposal, candidate, edits, notes = accepted
        attempt_lines = "\n".join(f"- {n}" for n in notes)
        version = next_version()
        write_version(version, candidate)
        (IMPROVE_DIR / version).mkdir(parents=True, exist_ok=True)
        (IMPROVE_DIR / version / "proposal.json").write_text(json.dumps(proposal, indent=2), encoding="utf-8")

        header = (f"## {version} — @@STATUS@@{label} ({date.today()})\n\n**Based on:** {current_version}\n\n"
                 f"**Why (from grader output on train):** {proposal.get('rationale', '(none given)')}\n\n"
                 f"**Weakest train metrics that drove this:** {', '.join(weakest)}\n\n"
                 f"{describe_edits(edits)}\n\n")
        if len(notes) > 1:  # the proposer needed JSON retries: say so
            header += f"**Proposer attempts (needed retries):**\n{attempt_lines}\n\n"
        if rejected_notes:  # earlier proposals this iteration that failed validation
            header += f"**Earlier proposals this iteration, rejected before testing:**\n{rejected_lines}\n\n"

        print(f"{version} written. Evaluating on train...", flush=True)
        new_grades, new_summary, new_score = evaluate(version, args.runs, IMPROVE_DIR / version, grader_llm)
        for g in new_grades:
            g["_dir"] = IMPROVE_DIR / version / "train"

        keep = new_score >= score and new_summary["pass_rate"] >= summary["pass_rate"]
        result = (f"**Train result ({args.runs} runs/task):** score {score:.3f} -> {new_score:.3f}, "
                  f"pass rate {summary['pass_rate']:.2f} -> {new_summary['pass_rate']:.2f}\n\n")
        decision = ("kept: train did not get worse." if keep
                    else "rejected: train got worse, so the next try builds on " + current_version + ".")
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
