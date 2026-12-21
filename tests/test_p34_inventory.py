import csv
import json

from tools.branch_decisions import decision
from tools.branch_inventory import INVENTORY, ROUTES, SNAPSHOT, family_for


def test_branch_review_is_complete_for_the_pinned_routes():
    heads = json.loads(SNAPSHOT.read_text(encoding="utf8"))
    with INVENTORY.open(encoding="utf8", newline="") as src:
        refs = {ref for row in csv.DictReader(src) for ref in row["branches"].split(" | ")}
    assert refs == set(heads)
    with ROUTES.open(encoding="utf8", newline="") as src:
        rows = list(csv.DictReader(src))
    assert len(rows) == len({row["route"] for row in rows}) > 0
    for row in rows:
        route = row["route"]
        family = family_for(route)
        assert family == row["family"] and family != "Inspect"
        baseline = "complete-revamp" in row["branches"].split(" | ")
        state, note = decision(route, family, baseline)
        assert state == row["review"] and state != "unreviewed"
        assert note == row["workflow or gap"]
        assert (state == "in baseline") == baseline


def test_test_double_endpoints_are_excluded_from_the_route_comparison():
    with ROUTES.open(encoding="utf8", newline="") as src:
        routes = {row["route"]: row for row in csv.DictReader(src)}
    assert "POST /failure/{key}" not in routes
    assert routes["POST /libraries/{library_id}/agent/query"]["review"] == "related"
    for kind in ("faces", "voices"):
        assert routes[f"POST /{kind}/cluster/{{cluster_id}}/main"]["review"] == "related"
    assert routes["POST /events/merge"]["review"] == "partial"
