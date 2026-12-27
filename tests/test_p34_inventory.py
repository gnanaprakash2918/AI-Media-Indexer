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
        present = row["branches"].split(" | ")
        baseline = "origin/main" in present
        state, note = decision(route, family, baseline, "complete-revamp" in present)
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
    assert routes["GET /search/stream"]["review"] == "related"
    assert (
        routes["GET /libraries/{library_id}/videos/{video_id}/sprites.vtt"]["review"] == "related"
    )
    for route in (
        "GET /councils",
        "POST /councils/{council_name}/vote",
        "GET /videos/{video_id}/summary",
        "PATCH /events/{event_id}",
        "POST /mcp",
        "POST /a2a/tasks",
        "GET /eval-queries",
        "GET /metrics/otel",
        "POST /libraries",
        "PATCH /libraries/{library_id}",
        "POST /videos/{video_id}/regions",
    ):
        assert routes[route]["review"] == "added"


def test_baseline_is_the_default_branch_and_every_source_ref_is_pinned():
    heads = json.loads(SNAPSHOT.read_text(encoding="utf8"))
    assert heads["main"] == heads["origin/main"]
    assert heads["complete-revamp"] != heads["main"]
    assert len(heads) == 21
    assert all(len(revision) == 40 for revision in heads.values())
    with ROUTES.open(encoding="utf8", newline="") as src:
        for row in csv.DictReader(src):
            assert set(row["branches"].split(" | ")) <= heads.keys()
