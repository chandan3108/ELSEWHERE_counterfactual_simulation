"""Reproduce the fixed-parameter network size and rewiring stress check."""
import argparse
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import study
import topology_study as model


SIZES = (16, 32)
LAYOUTS = 6
PAIRS = 16384
SWAPS_PER_GRAPH = 150


def rewire(graph, random, group):
    """Random endpoint swaps preserving every degree and the cross-group count."""
    adjacency = graph.copy()
    edges = [tuple(row) for row in np.argwhere(np.triu(graph, 1))]
    complete = 0

    def crosses(edge):
        i, j = edge
        return int((i < group) != (j < group))

    for _ in range(6000):
        i, j = random.choice(len(edges), 2, replace=False)
        a, b = edges[i]
        c, d = edges[j]
        if len({a, b, c, d}) < 4:
            continue
        if random.random() < .5:
            c, d = d, c
        candidate = [(min(a, c), max(a, c)), (min(b, d), max(b, d))]
        if any(adjacency[u, v] for u, v in candidate):
            continue
        if sum(map(crosses, candidate)) != crosses(edges[i]) + crosses(edges[j]):
            continue
        for u, v in (edges[i], edges[j]):
            adjacency[u, v] = adjacency[v, u] = False
        for u, v in candidate:
            adjacency[u, v] = adjacency[v, u] = True
        edges[i], edges[j] = candidate
        complete += 1
        if complete == SWAPS_PER_GRAPH:
            break

    assert complete == SWAPS_PER_GRAPH
    np.testing.assert_array_equal(adjacency.sum(axis=1), graph.sum(axis=1))
    assert adjacency[:group, group:].sum() == graph[:group, group:].sum()
    connected = np.zeros(2 * group, dtype=bool)
    connected[0] = True
    for _ in range(2 * group):
        connected |= adjacency[connected].any(axis=0)
    assert connected.all()
    return adjacency


def test_size(shops):
    graph_seed = 125600 + shops
    worlds = np.random.default_rng(graph_seed)
    results = []
    # Only the dimensions of the original model change for this check.
    with patch.multiple(study, NODES=shops, GROUP=shops // 2):
        early_case = study.Case("ring", "single", model.ORDER_LOAD, 4)
        initial_layouts = (study.graph("ring", 4), model.circular_layout(0, (0, 1, 2, 3)))
        for index in range(LAYOUTS):
            seed = 126100 + 10 * shops + index
            inputs = study.draws(seed, PAIRS)
            prefixes = study.prefix_pair(inputs, "ring")
            workloads = model.late_work(inputs, model.SLACK, model.CONTRAST)
            endings, saved_graphs = {}, {}
            for label, graph in zip(model.PRIMARY, initial_layouts):
                layout = rewire(graph, worlds, shops // 2)
                saved_graphs[label] = np.argwhere(np.triu(layout, 1)).tolist()
                difference = model.effects(prefixes, workloads, early_case, layout)
                endpoints = difference[:, -1].mean(axis=1)
                endings[label] = study.interval(endpoints, 1.96).tolist()
            results.append({"index": index, "draw_seed": seed, "edges": saved_graphs, "effects": endings})
    return {"shops": shops, "graph_seed": graph_seed, "tests": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    report = {"paired_runs_per_layout": PAIRS, "tested_layout_pairs_per_size": LAYOUTS,
              "margin": study.MARGIN, "swaps_per_graph": SWAPS_PER_GRAPH,
              "results": [test_size(size) for size in SIZES]}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "scale-results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    for group in report["results"]:
        rows = group["tests"]
        for row, label in product(rows, model.PRIMARY):
            estimate = row["effects"][label]
            print(group["shops"], row["index"], label, np.round(np.array(estimate) * 100, 3))


if __name__ == "__main__":
    main()
