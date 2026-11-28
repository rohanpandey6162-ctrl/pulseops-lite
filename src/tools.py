"""The 5 PulseOps tools, their JSON schemas, fault injection and duplicate-ticket protection.

Every tool returns a plain dict. Errors are {"error": "..."} so the agent loop can
hand them straight back to the model.
"""
import json
import re
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PRIORITIES = ("P1", "P2", "P3", "P4")

# Words ignored when matching a search query against docs.
STOPWORDS = {"a", "an", "the", "is", "are", "of", "to", "for", "and", "or", "in", "on",
             "what", "when", "who", "how", "should", "be", "do", "does", "if", "it"}

# ---------------------------------------------------------------- schemas

# Default descriptions. Later, an artifact version can override these.
DEFAULT_DESCRIPTIONS = {
    "search_docs": "Search the internal docs (architecture, runbooks, policies, on-call, notes) "
                   "and return the best matching documents.",
    "get_service": "Get one service's details: team, on-call, tier, availability SLO, "
                   "p99 latency target and dependencies.",
    "get_pr": "Get one pull request by number: title, service, status and risk flags.",
    "list_prs": "List pull requests filtered by status ('open', 'merged' or 'all').",
    "create_ticket_draft": "Create a local ticket draft. Returns a draft id. "
                           "Priority must be P1-P4 and a team is required.",
}

_PARAMS = {
    "search_docs": {
        "properties": {
            "query": {"type": "string", "description": "Words to search for."},
            "k": {"type": "integer", "description": "Max number of docs to return (default 3)."},
        },
        "required": ["query"],
    },
    "get_service": {
        "properties": {"name": {"type": "string", "description": "Service name, e.g. 'checkout-api'."}},
        "required": ["name"],
    },
    "get_pr": {
        "properties": {"number": {"type": "integer", "description": "Pull request number."}},
        "required": ["number"],
    },
    "list_prs": {
        "properties": {
            "status": {"type": "string", "enum": ["open", "merged", "all"],
                       "description": "Which PRs to list (default 'open')."},
        },
        "required": [],
    },
    "create_ticket_draft": {
        "properties": {
            "title": {"type": "string", "description": "Short ticket title."},
            "description": {"type": "string", "description": "What is wrong or needed."},
            "priority": {"type": "string", "enum": list(PRIORITIES), "description": "P1 (most urgent) to P4."},
            "team": {"type": "string", "description": "Owning team, e.g. 'payments'."},
        },
        "required": ["title", "description", "priority", "team"],
    },
}


def get_tool_schemas(descriptions=None):
    """Return the tool list in OpenAI function-calling format.

    `descriptions` optionally overrides the default description per tool name.
    """
    descriptions = {**DEFAULT_DESCRIPTIONS, **(descriptions or {})}
    schemas = []
    for name, params in _PARAMS.items():
        schemas.append({
            "type": "function",
            "function": {
                "name": name,
                "description": descriptions[name],
                "parameters": {"type": "object", **params},
            },
        })
    return schemas


# ---------------------------------------------------------------- helpers

def _stem(word):
    """Very small stemmer so 'payments' matches 'payment' and 'paged' matches 'page'."""
    for suffix in ("ing", "ed", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    return word[:-1] if word.endswith("e") and len(word) > 3 else word


def _words(text):
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return {_stem(t) for t in tokens if t not in STOPWORDS}


def _normalize(text):
    return " ".join(str(text).lower().split())


# ---------------------------------------------------------------- the toolbox

class ToolBox:
    """Holds the data, the faults and the created drafts for ONE run (one task).

    Make a new ToolBox per task so state never leaks between tasks.
    """

    def __init__(self, fault=None, data_dir=None):
        data_dir = Path(data_dir) if data_dir else DATA_DIR
        self.services = json.loads((data_dir / "services.json").read_text(encoding="utf-8"))
        self.prs = json.loads((data_dir / "prs.json").read_text(encoding="utf-8"))
        self.docs = {p.name: p.read_text(encoding="utf-8")
                     for p in sorted((data_dir / "docs").glob("*.md"))}
        self.teams = {s["team"] for s in self.services}

        self.fault = fault              # {"tool", "fail_times", "error"} or None
        self.call_counts = {}           # tool name -> number of calls so far
        self.tickets = []               # drafts created in this run

    # ---- public entry point

    def execute(self, name, arguments):
        """Run a tool by name. Always returns a dict, never raises."""
        tools = {
            "search_docs": self.search_docs,
            "get_service": self.get_service,
            "get_pr": self.get_pr,
            "list_prs": self.list_prs,
            "create_ticket_draft": self.create_ticket_draft,
        }
        if name not in tools:
            return {"error": "unknown_tool", "message": f"No tool named '{name}'."}

        self.call_counts[name] = self.call_counts.get(name, 0) + 1

        # Fault injection: the first `fail_times` calls to the faulty tool fail.
        if self.fault and self.fault["tool"] == name and self.call_counts[name] <= self.fault["fail_times"]:
            return {"error": self.fault["error"]}

        if not isinstance(arguments, dict):
            return {"error": "validation_error", "message": "Arguments must be a JSON object."}
        try:
            return tools[name](**arguments)
        except TypeError as exc:  # missing or unexpected argument
            return {"error": "validation_error", "message": str(exc)}

    # ---- the 5 tools

    def search_docs(self, query, k=3):
        try:
            k = max(1, int(k))
        except (TypeError, ValueError):
            return {"error": "validation_error", "message": "k must be an integer."}
        query_words = _words(str(query))
        scored = []
        for filename, text in self.docs.items():
            score = len(query_words & _words(filename + " " + text))
            if score > 0:
                scored.append((score, filename, text))
        scored.sort(key=lambda item: -item[0])  # stable: ties keep filename order
        return {"results": [{"doc": f, "text": t} for _, f, t in scored[:k]]}

    def get_service(self, name):
        wanted = _normalize(name)
        for service in self.services:
            if service["name"] == wanted:
                return service
        return {"error": "not_found"}

    def get_pr(self, number):
        try:
            number = int(str(number).lstrip("#"))
        except ValueError:
            return {"error": "validation_error", "message": "number must be an integer."}
        for pr in self.prs:
            if pr["number"] == number:
                return pr
        return {"error": "not_found"}

    def list_prs(self, status="open"):
        status = _normalize(status)
        if status not in ("open", "merged", "all"):
            return {"error": "validation_error", "message": "status must be 'open', 'merged' or 'all'."}
        return {"prs": [pr for pr in self.prs if status == "all" or pr["status"] == status]}

    def create_ticket_draft(self, title, description, priority, team):
        # Validation
        if not isinstance(title, str) or not title.strip():
            return {"error": "validation_error", "message": "title is required."}
        priority = str(priority).strip().upper()
        if priority not in PRIORITIES:
            return {"error": "validation_error", "message": "priority must be one of P1, P2, P3, P4."}
        team = _normalize(team) if isinstance(team, str) else ""
        if not team:
            return {"error": "validation_error", "message": "team is required."}
        if team not in self.teams:
            return {"error": "validation_error",
                    "message": f"unknown team '{team}'. Known teams: {', '.join(sorted(self.teams))}."}

        # Duplicate protection (done in code, not by prompt): same team + priority + title
        # returns the existing draft instead of creating a second one.
        key = (team, priority, _normalize(title))
        for ticket in self.tickets:
            if ticket["_key"] == key:
                return {**self._public(ticket), "duplicate": True,
                        "message": "An identical draft already exists; no new draft was created."}

        ticket = {
            "draft_id": f"DRAFT-{len(self.tickets) + 1:03d}",
            "title": title.strip(),
            "description": str(description).strip(),
            "priority": priority,
            "team": team,
            "_key": key,
        }
        self.tickets.append(ticket)
        return self._public(ticket)

    @staticmethod
    def _public(ticket):
        return {k: v for k, v in ticket.items() if not k.startswith("_")}
