"""Quick checks for tools.py. Run:  python src/test_tools.py"""
from tools import ToolBox, get_tool_schemas

passed = 0


def check(label, condition):
    global passed
    assert condition, f"FAILED: {label}"
    passed += 1
    print(f"PASS  {label}")


# ---- schemas
schemas = get_tool_schemas()
names = [s["function"]["name"] for s in schemas]
check("5 tool schemas with the expected names",
      names == ["search_docs", "get_service", "get_pr", "list_prs", "create_ticket_draft"])
check("every required param exists in properties",
      all(set(s["function"]["parameters"]["required"]) <= set(s["function"]["parameters"]["properties"])
          for s in schemas))
check("description override works",
      get_tool_schemas({"get_pr": "X"})[2]["function"]["description"] == "X")

# ---- lookups
tb = ToolBox()
check("get_service returns the right record", tb.execute("get_service", {"name": "pricing-service"})["slo_availability"] == 99.5)
check("get_service unknown -> not_found", tb.execute("get_service", {"name": "ledger-sync"}) == {"error": "not_found"})
check("get_pr 101 -> fraud-service", tb.execute("get_pr", {"number": 101})["service"] == "fraud-service")
check("get_pr accepts '#101' string", tb.execute("get_pr", {"number": "#101"})["number"] == 101)
check("get_pr unknown -> not_found", tb.execute("get_pr", {"number": 999}) == {"error": "not_found"})
check("list_prs default = open (101,102,103)",
      [p["number"] for p in tb.execute("list_prs", {})["prs"]] == [101, 102, 103])
check("list_prs merged = 104", [p["number"] for p in tb.execute("list_prs", {"status": "merged"})["prs"]] == [104])
check("list_prs bad status -> validation_error", tb.execute("list_prs", {"status": "x"})["error"] == "validation_error")

# ---- search
hits = tb.execute("search_docs", {"query": "when to page payments oncall for checkout-api"})["results"]
check("search_docs finds the checkout runbook first", hits and hits[0]["doc"] == "runbook-checkout.md")
check("search_docs respects k", len(tb.execute("search_docs", {"query": "service", "k": 1})["results"]) <= 1)
check("search_docs with no match -> empty list", tb.execute("search_docs", {"query": "zzzz"})["results"] == [])

# ---- unknown tool / bad arguments
check("unknown tool -> error", tb.execute("delete_everything", {})["error"] == "unknown_tool")
check("missing argument -> validation_error", tb.execute("get_service", {})["error"] == "validation_error")
check("extra argument -> validation_error", tb.execute("get_service", {"name": "x", "foo": 1})["error"] == "validation_error")

# ---- ticket validation
tb = ToolBox()
good = {"title": "Document retries", "description": "d", "priority": "P3", "team": "risk"}
check("bad priority rejected", tb.execute("create_ticket_draft", {**good, "priority": "P9"})["error"] == "validation_error")
check("missing team rejected", tb.execute("create_ticket_draft", {**good, "team": ""})["error"] == "validation_error")
check("unknown team rejected", tb.execute("create_ticket_draft", {**good, "team": "ghosts"})["error"] == "validation_error")
check("empty title rejected", tb.execute("create_ticket_draft", {**good, "title": "  "})["error"] == "validation_error")
check("no drafts created by invalid input", len(tb.tickets) == 0)
first = tb.execute("create_ticket_draft", good)
check("valid ticket returns a draft id", first["draft_id"] == "DRAFT-001" and first["priority"] == "P3")
check("lowercase priority is accepted", tb.execute("create_ticket_draft", {**good, "title": "Other", "priority": "p2"})["priority"] == "P2")

# ---- duplicate protection
tb = ToolBox()
a = tb.execute("create_ticket_draft", good)
b = tb.execute("create_ticket_draft", {**good, "title": "  document   RETRIES "})  # same ticket, messy spacing/case
check("duplicate returns the SAME draft id", a["draft_id"] == b["draft_id"] and b["duplicate"] is True)
check("duplicate does not create a second draft", len(tb.tickets) == 1)
c = tb.execute("create_ticket_draft", {**good, "title": "A different problem"})
check("a genuinely different ticket is still created", c["draft_id"] == "DRAFT-002" and len(tb.tickets) == 2)
check("internal keys are not leaked", "_key" not in a)

# ---- fault injection (same shape as task D06: get_service fails twice)
fault = {"tool": "get_service", "fail_times": 2, "error": "503 upstream timeout"}
tb = ToolBox(fault=fault)
r1 = tb.execute("get_service", {"name": "pricing-service"})
r2 = tb.execute("get_service", {"name": "pricing-service"})
r3 = tb.execute("get_service", {"name": "pricing-service"})
check("1st call returns the injected error", r1 == {"error": "503 upstream timeout"})
check("2nd call returns the injected error", r2 == {"error": "503 upstream timeout"})
check("3rd call succeeds", r3["team"] == "catalog")
check("fault does not affect other tools", ToolBox(fault=fault).execute("get_pr", {"number": 101})["number"] == 101)
check("each ToolBox has its own fault counter", ToolBox(fault=fault).execute("get_service", {"name": "x"}) == {"error": "503 upstream timeout"})

print(f"\nAll {passed} checks passed.")
