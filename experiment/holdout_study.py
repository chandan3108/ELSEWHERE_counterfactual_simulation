"""Outcome-blind stress test of fixed-degree partner swaps on new late maps.

The graph, order service and workload assignment grid is fixed here. The runner
keeps every eligible draw, including no-reversal cases, without model fitting.
"""
import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
from statistics import NormalDist
from unittest.mock import patch

import numpy as np

import placement_study as placement
import study
import topology_study as topology


OPENINGS = ((16, "ring"), (16, "mesh"), (32, "ring"))
SWAPS = (2, 4)
GRAPHS_PER_CELL = 8
WORLDS = 16384
GRAPH_SEED = 139101
WORLD_SEED = 149101
OFFSET_SEED = 159101
OFFSET = .16
ASSIGNMENTS = ("aligned", "shuffled")
SERVICE = {"persistent": study.simulate_tail, "finite": placement.run_service_tail}
SWITCHES_PER_SHOP = 3


def local_graph(rng):
    """Start with a degree-four ring and draw valid simple-edge switches."""
    count = study.GROUP
    ring = np.arange(count)
    edges = sorted({tuple(sorted((i, int(j)))) for span in (1, 2)
                    for i, j in enumerate((ring + span) % count)})
    active = set(edges)
    switches = 0
    while switches < SWITCHES_PER_SHOP * count:
        first, second = rng.choice(len(edges), 2, replace=False)
        a, b = edges[first]
        c, d = edges[second]
        if len({a, b, c, d}) < 4:
            continue
        if rng.integers(2):
            c, d = d, c
        left, right = tuple(sorted((a, d))), tuple(sorted((c, b)))
        if left in active or right in active:
            continue
        active.difference_update((edges[first], edges[second]))
        active.update((left, right))
        edges[first], edges[second] = left, right
        switches += 1
    matrix = np.zeros((count, count), dtype=bool)
    for a, b in edges:
        matrix[a, b] = matrix[b, a] = True
    return matrix


def matching(matrix, count, rng, exclude=()):
    if count == 0:
        return []
    edges = np.argwhere(np.triu(matrix, 1))
    used = set(exclude)
    pairs = []
    for a, b in rng.permutation(edges):
        if a not in used and b not in used:
            if rng.integers(2):
                a, b = b, a
            pairs.append((int(a), int(b)))
            used.update((a, b))
            if len(pairs) == count:
                return pairs
    return None


def connected(graph):
    reached = np.zeros(len(graph), dtype=bool)
    reached[0] = True
    for _ in range(len(graph)):
        next_reach = reached | graph[reached].any(axis=0)
        if np.array_equal(next_reach, reached):
            return bool(reached.all())
        reached = next_reach
    return bool(reached.all())


def maps(rng, swaps):
    g = study.GROUP
    for _ in range(256):
        outgoing, receiving = local_graph(rng), local_graph(rng)
        focal = rng.choice(np.flatnonzero(outgoing[0]), swaps, replace=False).tolist()
        other = matching(outgoing, 4 - swaps, rng, [0, *focal])
        receivers = matching(receiving, 4, rng)
        if other is None or receivers is None:
            continue
        sources = [(0, shop) for shop in focal] + other
        base = np.zeros((2 * g, 2 * g), dtype=bool)
        for (a, b), (c, d) in zip(sources, receivers):
            outgoing[a, b] = outgoing[b, a] = False
            receiving[c, d] = receiving[d, c] = False
        base[:g, :g], base[g:, g:] = outgoing, receiving
        first, second = base.copy(), base.copy()
        for i, ((a, b), (c, d)) in enumerate(zip(sources, receivers)):
            first[a, g + c] = first[g + c, a] = True
            first[b, g + d] = first[g + d, b] = True
            if i < swaps:
                c, d = d, c
            second[a, g + c] = second[g + c, a] = True
            second[b, g + d] = second[g + d, b] = True
        if connected(first) and connected(second):
            placement.check_graph(first)
            placement.check_graph(second)
            np.testing.assert_array_equal(first[:g, :g], second[:g, :g])
            np.testing.assert_array_equal(first[g:, g:], second[g:, g:])
            for axis in (0, 1):
                np.testing.assert_array_equal(first[:g, g:].sum(axis=axis), second[:g, g:].sum(axis=axis))
            assert first[0, g:].sum() == second[0, g:].sum() == swaps
            assert int(np.logical_xor(first[:g, g:], second[:g, g:]).sum()) == 4 * swaps
            return first, second
    raise RuntimeError("Could not draw a connected pair of late maps with the prescribed degrees")


def offsets(graphs, rng):
    g = study.GROUP
    first, second = (graph[0, g:] for graph in graphs)
    assert not np.any(first & second)
    aligned = np.full(g, -OFFSET)
    aligned[first] = OFFSET
    remaining = rng.permutation(np.flatnonzero(~(first | second)))
    aligned[remaining[:len(remaining) // 2]] = OFFSET
    shuffled = rng.permutation(aligned)
    assert np.all(np.sort(aligned) == np.sort(shuffled))
    assert np.isclose(aligned.mean(), 0.)
    return aligned, shuffled


def classify(arms, margin):
    first, second = arms
    return bool((first[2] < -margin and second[1] > margin) or
                (second[2] < -margin and first[1] > margin))


def evaluate(index, opening, swaps, critical):
    graphs = maps(np.random.default_rng(GRAPH_SEED + index), swaps)
    raw = study.draws(WORLD_SEED + index, WORLDS)
    prefixes = study.prefix_pair(raw, opening)
    work = topology.late_work(raw, topology.SLACK, topology.CONTRAST)
    case = study.Case(opening, "staggered", topology.ORDER_LOAD, 0)
    variants = []
    for label, shift in zip(ASSIGNMENTS, offsets(graphs, np.random.default_rng(OFFSET_SEED + index))):
        inputs = []
        for branch in work:
            perturbed = branch.work.copy()
            perturbed[:, study.DUE:, study.GROUP:] += shift
            inputs.append(replace(branch, work=perturbed))
        for duration, run_tail in SERVICE.items():
            effects = []
            for graph in graphs:
                tails = tuple(run_tail(branch, prefix, case, graph) for branch, prefix in zip(inputs, prefixes))
                effects.append(placement.effect(tails))
            arms = [study.interval(effect, critical).tolist() for effect in effects]
            direction = int(np.sign(arms[1][0] - arms[0][0]))
            variants.append({"workload_assignment": label, "service": duration,
                             "receiver_offsets": shift.tolist(), "closing": arms,
                             "second_minus_first": study.interval(effects[1] - effects[0], critical).tolist(),
                             "reversal_point": bool(arms[0][0] * arms[1][0] < 0),
                             "reversal_adjusted": classify(arms, 0.),
                             "reversal_practical": classify(arms, study.MARGIN),
                             "direction": direction})
    return {"shops": study.NODES, "opening": opening, "swaps": swaps,
            "graph_seed": GRAPH_SEED + index, "offset_seed": OFFSET_SEED + index,
            "world_seed": WORLD_SEED + index, "edges": [placement.columns(graph) for graph in graphs],
            "variants": variants}


def experiment():
    design = list(product(OPENINGS, SWAPS, range(GRAPHS_PER_CELL)))
    comparisons = len(design) * len(ASSIGNMENTS) * len(SERVICE) * 3
    critical = NormalDist().inv_cdf(1 - .05 / (2 * comparisons))
    rows = []
    for index, ((nodes, opening), swaps, _) in enumerate(design):
        with patch.multiple(study, NODES=nodes, GROUP=nodes // 2):
            row = evaluate(index, opening, swaps, critical)
        rows.append(row)
    return {"worlds_per_graph_pair": WORLDS, "graphs_per_cell": GRAPHS_PER_CELL,
            "offset_amplitude": OFFSET, "service_periods": placement.SERVICE_PERIODS,
            "opening_design": OPENINGS, "swaps": SWAPS, "accepted_local_switches_per_shop": SWITCHES_PER_SHOP,
            "margin": study.MARGIN, "simultaneous_intervals": comparisons, "adjusted_multiplier": critical,
            "deadline": "staggered", "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    result = experiment()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "holdout-results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                                     encoding="utf8")
    for label, duration in product(ASSIGNMENTS, SERVICE):
        for swaps in SWAPS:
            rows = [record for row in result["rows"] if row["swaps"] == swaps for record in row["variants"]
                    if record["workload_assignment"] == label and record["service"] == duration]
            counts = [sum(r[key] for r in rows) for key in ("reversal_point", "reversal_adjusted", "reversal_practical")]
            print(label, duration, swaps, f"sign reversals / adjusted / practical: {counts} of {len(rows)}")


if __name__ == "__main__":
    main()
