"""Fixed-mixing, matched-history experiment with paired queue and service controls."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import NormalDist
from unittest.mock import patch

import numpy as np

import study
import topology_study as topology


CONFIRM_PAIRS = 32768
SCREEN_PAIRS = 8192
PRIMARY_SEED = 127401
SWAP_SEED = 127711
SCREEN_SEED = 127601
PRIMARY_CONFIGS = ((16, "ring", "single"), (16, "ring", "staggered"),
                   (16, "mesh", "single"), (16, "mesh", "staggered"),
                   (32, "ring", "single"), (32, "ring", "staggered"))
PARTNER_SHIFTS = (0., .16)
WORKLOADS = (0., .12, .24)
DOSES = (.16, .20, .24, .28, .32, .36)
PLACEMENT = ("worker stays local", "worker faces across")
PARTNERS = ("aid linked to less busy shops", "aid linked to busier shops")
CROSS_LINKS = 8
REPLAY_FILE = "PLAY-PARTNERS.html"
SERVICE_PERIODS = 3
MARGIN = study.MARGIN


def columns(graph):
    return np.argwhere(np.triu(graph, 1)).tolist()


def check_graph(graph):
    assert not graph.diagonal().any() and np.array_equal(graph, graph.T)
    assert np.all(graph.sum(axis=1) == 4)
    assert graph[:study.GROUP, study.GROUP:].sum() == CROSS_LINKS
    seen = np.zeros(study.NODES, dtype=bool)
    seen[0] = True
    for _ in range(study.NODES):
        seen |= graph[seen].any(axis=0)
    assert seen.all()


def outward_graph():
    """Move four of Shop 01's neighbors across the original community cut."""
    g = study.GROUP
    graph = topology.circular_layout(2, ())
    a_ring = (1, 2, g - 2, g - 1)
    for position, a in enumerate(a_ring):
        b = g + 2 * position
        assert graph[0, a] and graph[b, b + 1]
        graph[0, a] = graph[a, 0] = False
        graph[b, b + 1] = graph[b + 1, b] = False
        graph[0, b] = graph[b, 0] = True
        graph[a, b + 1] = graph[b + 1, a] = True
    check_graph(graph)
    return graph


def rotated(outward, rotation):
    g = study.GROUP
    permutation = np.r_[(np.arange(g) - rotation) % g, np.arange(g, study.NODES)]
    return outward[np.ix_(permutation, permutation)]


def placement_graphs():
    outward = outward_graph()
    local = rotated(outward, study.GROUP // 2)
    check_graph(local)
    assert local[0, study.GROUP:].sum() == 0 and outward[0, study.GROUP:].sum() == 4
    return local, outward


def partner_layout(busy, swap_mask):
    """Change selected cross-group partner pairs with the local blocks fixed."""
    g = study.GROUP
    layout = busy.copy()
    order = np.arange(g)
    for pair in range(CROSS_LINKS // 2):
        if swap_mask & (1 << pair):
            first = 2 * pair
            order[first:first + 2] = order[first:first + 2][::-1]
    layout[:g, g:] = busy[:g, g:][:, order]
    layout[g:, :g] = layout[:g, g:].T
    check_graph(layout)
    np.testing.assert_array_equal(layout[:g, :g], busy[:g, :g])
    np.testing.assert_array_equal(layout[g:, g:], busy[g:, g:])
    np.testing.assert_array_equal(layout[:g, g:].sum(axis=0), busy[:g, g:].sum(axis=0))
    np.testing.assert_array_equal(layout[:g, g:].sum(axis=1), busy[:g, g:].sum(axis=1))
    return layout


def partner_graphs():
    busy = outward_graph()
    return partner_layout(busy, (1 << (CROSS_LINKS // 2)) - 1), busy


def with_partner_skew(inputs, shift):
    offset = np.where(np.arange(study.GROUP) % 2 == 0, shift, -shift)
    pairs = []
    for branch in inputs:
        work = branch.work.copy()
        work[:, study.DUE:, study.GROUP:] += offset
        pairs.append(replace(branch, work=work))
    return tuple(pairs)


def service_tape(schedule, duration):
    """Move an order's total planned workload into its first service periods."""
    due_steps = study.DUE, (study.DUE if schedule == "single" else study.DUE + 2)
    times = np.arange(study.DUE, study.ROUNDS)[:, None]
    start = np.asarray(due_steps)
    tail = study.ROUNDS - start
    periods = np.minimum(duration, tail)
    rate = np.where((times >= start) & (times < start + periods), tail / periods, 0)
    np.testing.assert_allclose(rate.sum(axis=0), tail)
    return rate


def run_service_tail(inputs, prefix, scenario, adjacency):
    """The matched tail with total order work conserved and completed sooner."""
    weights = study.network_weights(adjacency)
    previous = prefix.overloaded[:, -1]
    service = service_tape(scenario.schedule, SERVICE_PERIODS)
    trace = np.empty((len(inputs.capacity), study.ROUNDS - study.DUE, study.NODES), dtype=bool)
    for offset, rates in enumerate(service):
        pressure = study.SPILLOVER * np.einsum("bi,ij->bj", previous, weights)
        due_work = scenario.load * np.einsum("bgn,g->bn", prefix.pending, rates)
        previous = inputs.work[:, study.DUE + offset] + pressure + due_work > inputs.capacity
        trace[:, offset] = previous
    return trace


def summary(row):
    average = row.mean(axis=2)
    return {"by_step": study.interval(average, 1.96).tolist(),
            "final": study.interval(average[:, -1], 1.96).tolist(),
            "by_group": study.interval(row[:, -1].reshape(-1, 2, study.GROUP).mean(axis=2), 1.96).tolist(),
            "by_shop_at_first_due": study.interval(row[:, 0], 1.96).tolist(),
            "by_shop_at_close": study.interval(row[:, -1], 1.96).tolist()}


def diff(tails):
    return tails[1].astype(np.int8) - tails[0]


def effect(tails):
    return diff(tails)[:, -1].mean(axis=1)


def pack_comparison(traces, names, critical):
    effects = [effect(tail) for tail in traces]
    result = {name: summary(diff(tail)) for name, tail in zip(names, traces)}
    for name, values in zip(names, effects):
        result[name]["adjusted_final"] = study.interval(values, critical).tolist()
    delta = effects[1] - effects[0]
    result["paired_gap"] = study.interval(delta, 1.96).tolist()
    result["adjusted_gap"] = study.interval(delta, critical).tolist()
    return result


def reference_case(family, schedule, seed, layout_fn, names, shift, critical, queue_controls):
    raw = study.draws(seed, CONFIRM_PAIRS)
    prefixes = study.prefix_pair(raw, family)
    input_pair = with_partner_skew(topology.late_work(raw, topology.SLACK, topology.CONTRAST), shift)
    for branch in input_pair:
        np.testing.assert_array_equal(branch.work[:, :study.DUE], raw.work[:, :study.DUE])
    case = study.Case(family, schedule, topology.ORDER_LOAD, 0)
    graphs = layout_fn()
    main = [topology.run_pair(prefixes, input_pair, case, graph) for graph in graphs]
    result = {"shops": study.NODES, "opening": family, "deadline": schedule, "seed": seed,
              "partner_skew": shift, "edges": dict(zip(names, map(columns, graphs))),
              "extra_accepted_orders_by_shop":
                  study.interval((prefixes[1].pending - prefixes[0].pending).sum(axis=1), 1.96).tolist(),
              "endogenous": pack_comparison(main, names, critical)}

    if queue_controls:
        ctrl, aid = prefixes
        held_queue = ctrl, replace(aid, pending=ctrl.pending)
        frozen = [topology.run_pair(held_queue, input_pair, case, graph) for graph in graphs]
        assert all(np.all(diff(tail) <= 0) for tail in frozen)
        result["same_queue"] = pack_comparison(frozen, names, critical)
        result["gap_change_after_queue_control"] = study.interval(
            (effect(main[1]) - effect(main[0])) - (effect(frozen[1]) - effect(frozen[0])), 1.96
        ).tolist()
        finite = [tuple(run_service_tail(branch, prefix, case, graph)
                        for branch, prefix in zip(input_pair, prefixes)) for graph in graphs]
        result["finite_service"] = pack_comparison(finite, names, critical)

    return result, prefixes, main


def sensitivity():
    rows = []
    raw = study.draws(SCREEN_SEED, SCREEN_PAIRS)
    prefixes = study.prefix_pair(raw, "ring")
    graphs = placement_graphs()
    for skew in WORKLOADS:
        inputs = topology.late_work(raw, topology.SLACK, skew)
        for load in DOSES:
            scenario = study.Case("ring", "single", load, 0)
            tails = [topology.run_pair(prefixes, inputs, scenario, graph) for graph in graphs]
            means = [study.interval(effect(tail), 1.96).tolist() for tail in tails]
            rows.append({"group_workload_difference": skew, "work_per_order": load,
                         "effects": dict(zip(PLACEMENT, means)),
                         "paired_gap": study.interval(effect(tails[1]) - effect(tails[0]), 1.96).tolist()})
    return rows


def replay_record(result, prefixes, tails, names):
    closing = [effect(tail) for tail in tails]
    expected = np.array([result["endogenous"][name]["final"][0] for name in names])
    if np.prod(expected) >= 0:
        return None
    signs = np.sign(expected)
    early_gain = (prefixes[0].overloaded[:, -1].sum(axis=1) -
                  prefixes[1].overloaded[:, -1].sum(axis=1)) > 0
    matches = early_gain & (closing[0] * signs[0] > 0) & (closing[1] * signs[1] > 0)
    clear = matches & (np.abs(closing[0]) >= 2 / study.NODES) & (np.abs(closing[1]) >= 2 / study.NODES)
    candidates = np.flatnonzero(clear if clear.any() else matches)
    if not len(candidates):
        return None
    world = int(candidates[0])
    return {"mode": "partners", "busyAfterDeadline": list(range(study.GROUP, study.NODES, 2)),
            "world": world, "seed": result["seed"], "steps": study.ROUNDS,
            "groupSize": study.GROUP, "deadline": study.DUE, "aidShop": 0,
            "referencePairs": CONFIRM_PAIRS, "earlyEdges": columns(study.graph(result["opening"], 0)),
            "orders": [prefix.orders[world].tolist() for prefix in prefixes],
            "scenes": [
                {"label": name, "edges": result["edges"][name], "crossEdges": CROSS_LINKS,
                 "closing": result["endogenous"][name]["final"],
                 "boards": [np.concatenate((prefix.overloaded[world], tail[world])).tolist()
                            for prefix, tail in zip(prefixes, paths)]}
                for name, paths in zip(names, tails)]}


def experiment():
    # Each deployment family covers both interval signs and their paired gap.
    critical = NormalDist().inv_cdf(1 - .05 / (2 * 3 * len(PRIMARY_CONFIGS)))
    strict_critical = NormalDist().inv_cdf(
        1 - .05 / (2 * len(PRIMARY_CONFIGS) * (3 * len(PARTNER_SHIFTS) + 1))
    )
    placement = []
    for i, (nodes, family, schedule) in enumerate(PRIMARY_CONFIGS):
        with patch.multiple(study, NODES=nodes, GROUP=nodes // 2):
            row, _, _ = reference_case(
                family, schedule, PRIMARY_SEED + i, placement_graphs, PLACEMENT, 0., critical, True)
            placement.append(row)

    partners = []
    replay = None
    for i, (nodes, family, schedule) in enumerate(PRIMARY_CONFIGS):
        with patch.multiple(study, NODES=nodes, GROUP=nodes // 2):
            panels, differences = [], []
            for skew in PARTNER_SHIFTS:
                row, prefixes, main = reference_case(
                    family, schedule, SWAP_SEED + i, partner_graphs, PARTNERS, skew, strict_critical, True
                )
                if (nodes, family, schedule, skew) == (16, "ring", "staggered", .16):
                    replay = replay_record(row, prefixes, main, PARTNERS)
                panels.append(row)
                differences.append(effect(main[1]) - effect(main[0]))
            partners.append({"shops": nodes, "opening": family, "deadline": schedule, "scenarios": panels,
                             "skew_interaction": study.interval(differences[1] - differences[0],
                                                                strict_critical).tolist()})
    return {"pairs_per_reference": CONFIRM_PAIRS, "cross_links": CROSS_LINKS, "margin": MARGIN,
            "family_adjusted_critical": critical, "partner_adjusted_critical": strict_critical,
            "finite_service_periods": SERVICE_PERIODS, "placement": placement, "partner_swaps": partners,
            "sweep": {"paired_runs": SCREEN_PAIRS, "seed": SCREEN_SEED, "rows": sensitivity()},
            "replay": replay}


def write_replay(data, path):
    marker = topology.REPLAY_DATA
    template = Path(__file__).with_name("topology.template.html").read_text(encoding="utf8")
    assert template.count(marker) == 1
    (path / REPLAY_FILE).write_text(
        template.replace(marker, json.dumps(data, separators=(",", ":"), allow_nan=False)),
        encoding="utf8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    data = experiment()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "placement-results.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    if data["replay"] is not None:
        write_replay(data["replay"], args.output)
    for row in data["placement"]:
        print(row["shops"], row["opening"], row["deadline"])
        for trial in ("endogenous", "same_queue", "finite_service"):
            print(trial, *[np.round(np.array(row[trial][label]["final"]) * 100, 3) for label in PLACEMENT],
                  "gap", np.round(np.array(row[trial]["paired_gap"]) * 100, 3))
    for entry in data["partner_swaps"]:
        for row in entry["scenarios"]:
            print("partners", row["shops"], row["opening"], row["deadline"], row["partner_skew"])
            for trial in ("endogenous", "same_queue", "finite_service"):
                print(trial, *[np.round(np.array(row[trial][label]["final"]) * 100, 3) for label in PARTNERS])


if __name__ == "__main__":
    main()
