"""Recount key manuscript results from saved intervals. Run with python3 verify_results.py."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT / (name + "-results.json")).read_text())


def reversal(bounds, margin=0):
    a, b = sorted(bounds)
    return a[2] < -margin and b[1] > margin


def main():
    placement = load("placement")
    assert len(placement["sweep"]["rows"]) == 18
    replay = placement["replay"]
    assert [sum(x >= 0 for row in arm for x in row) for arm in replay["orders"]] == [14, 17]
    assert [round(s["closing"][0]*100, 2) for s in replay["scenes"]] == [1.02, -0.49]
    for name in ("PARTNERS", "NETWORKS"):
        page = (ROOT / f"PLAY-{name}.html").read_text()
        payload = page.split('id="data">')[1].split("</script>")[0]
        template = (ROOT / "topology.template.html").read_text()
        assert page == template.replace("{{ELSEWHERE_TOPOLOGY_DATA}}", payload)
        if name == "PARTNERS":
            assert json.loads(payload) == replay

    rows = load("holdout")["rows"]
    assert len(rows) == 48
    for label, expected in [("aligned", (24, 8)), ("shuffled", (11, 2))]:
        pairs = [v["closing"] for r in rows if r["swaps"] == 4 for v in r["variants"]
                 if v["service"] == "finite" and v["workload_assignment"] == label]
        assert len(pairs) == 24
        assert tuple(sum(reversal(p, m) for p in pairs) for m in (0, .005)) == expected

    for name, group, effort, expected in [
        ("queue", "aligned", .75, (28, None)),
        ("queue", "aligned", 1.5, (0, 31)),
        ("queue-gap", "origin_busier", 1.5, (34, 0)),
    ]:
        pairs = [v["layouts"] for r in load(name)["rows"] for v in r["variants"]
                 if v["release"] == "two_batches" and v["workloads"] == group
                 and v["order_effort_mean"] == effort]
        assert len(pairs) == 36
        for key, count in zip(("late_average", "closing"), expected):
            intervals = [[x[key] for x in pair] for pair in pairs]
            if count is not None:
                assert sum(map(reversal, intervals)) == count
            if key == "late_average":
                assert not any(reversal(x, .01) for x in intervals)

    budgets = load("budget")["budgets"]
    assert [[m["correct"] for m in b["table"]] for b in budgets] == [
        [145,133,124,133], [165,161,159,159], [177,168,172,172], [180,178,177,179]]
    assert all(m["wrong"] == 0 and m["total"] == 180 for b in budgets for m in b["table"])
    print("Verified replay, sweep size, held-out maps, queue comparisons and budget table.")


if __name__ == "__main__":
    main()
