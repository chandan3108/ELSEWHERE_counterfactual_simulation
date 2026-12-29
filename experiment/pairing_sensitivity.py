"""Post-hoc check of two and four swaps on the same declared late maps."""
import argparse
from dataclasses import replace
from itertools import combinations
import json
from pathlib import Path
from statistics import NormalDist
from unittest.mock import patch

import numpy as np

import holdout_study as holdout
import placement_study as placement
import study
import topology_study as topology


WORLDS = 16_384
WORLD_SEED = 169_101
CONDITIONS = ((topology.CONTRAST, False), (0., False), (topology.CONTRAST, True), (0., True))
EXCHANGES = 4
SWAP_OPTIONS = ((), *combinations(range(EXCHANGES), 2), tuple(range(EXCHANGES)))


def adjacency(edges):
    graph = np.zeros((study.NODES, study.NODES), dtype=bool)
    a, b = np.asarray(edges).T
    graph[a, b] = graph[b, a] = True
    return graph


def intermediate_maps(edges):
    busy, quiet = map(adjacency, edges)
    half = study.GROUP
    before = busy[:half, half:]
    after = quiet[:half, half:]
    shops = np.flatnonzero((before != after).any(axis=1))
    assert shops[0] == 0 and len(shops) == EXCHANGES + 1
    partners = []
    for shop in shops[1:]:
        original = np.flatnonzero(before[shop] & ~after[shop])
        replacement = np.flatnonzero(after[shop] & ~before[shop])
        assert len(original) == len(replacement) == 1
        a, b = original.item() + half, replacement.item() + half
        assert busy[0, b] and quiet[0, a]
        partners.append((int(shop), a, b))
    maps = {}
    for choice in SWAP_OPTIONS:
        result = busy.copy()
        for i in choice:
            shop, a, b = partners[i]
            result[shop, a] = result[a, shop] = False
            result[0, b] = result[b, 0] = False
            result[shop, b] = result[b, shop] = True
            result[0, a] = result[a, 0] = True
        if not holdout.connected(result):
            continue
        placement.check_graph(result)
        assert result[0, half:].sum() == EXCHANGES
        for axis in (0, 1):
            np.testing.assert_array_equal(result[:half, half:].sum(axis=axis), before.sum(axis=axis))
        maps[choice] = result
    np.testing.assert_array_equal(maps[SWAP_OPTIONS[-1]], quiet)
    return partners, maps


def comparisons(effects, margin):
    start, finish = effects[()], effects[SWAP_OPTIONS[-1]]
    candidates = {choice: effect for choice, effect in effects.items() if len(choice) == 2}
    return {"four": holdout.classify([start, finish], margin),
            "two_from_busy": [choice for choice, effect in candidates.items()
                              if holdout.classify([start, effect], margin)],
            "two_from_quiet": [choice for choice, effect in candidates.items()
                               if holdout.classify([effect, finish], margin)]}


def evaluate(row, index, critical):
    partners, maps = intermediate_maps(row["edges"])
    raw = study.draws(WORLD_SEED + index, WORLDS)
    case = study.Case(row["opening"], "staggered", topology.ORDER_LOAD, 0)
    aligned = next(item for item in row["variants"] if item["workload_assignment"] == "aligned")
    variants = []
    for gap, nonnegative in CONDITIONS:
        opening_inputs = replace(raw, work=np.maximum(raw.work, 0.)) if nonnegative else raw
        prefixes = study.prefix_pair(opening_inputs, row["opening"])
        base, _ = topology.late_work(raw, topology.SLACK, gap, keep_aid=False)
        work = base.work.copy()
        work[:, study.DUE:, study.GROUP:] += aligned["receiver_offsets"]
        if nonnegative:
            np.maximum(work, 0., out=work)
        aided = work.copy()
        aided[:, study.DUE:, 0] -= study.AID
        inputs = replace(base, work=work), replace(base, work=aided)
        effects = {}
        for choice, graph in maps.items():
            tails = tuple(placement.run_service_tail(arm, prefix, case, graph)
                          for arm, prefix in zip(inputs, prefixes))
            effects[choice] = study.interval(placement.effect(tails), critical).tolist()
        variants.append({"group_gap": gap, "nonnegative_background": nonnegative,
                         "sign": comparisons(effects, 0.),
                         "practical": comparisons(effects, study.MARGIN),
                         "effects": [{"exchanges": option, "closing": effect} for option, effect in effects.items()]})
    return {"shops": row["shops"], "opening": row["opening"], "graph_seed": row["graph_seed"],
            "world_seed": WORLD_SEED + index, "partner_options": partners,
            "variants": variants}


def experiment(original):
    four_swaps = [row for row in original["rows"] if row["swaps"] == EXCHANGES]
    # Count even structurally infeasible subsets in the multiplicity correction.
    family_size = len(four_swaps) * len(SWAP_OPTIONS) * len(CONDITIONS)
    multiplier = NormalDist().inv_cdf(1 - .05 / (2 * family_size))
    rows = []
    for index, row in enumerate(four_swaps):
        with patch.multiple(study, NODES=row["shops"], GROUP=row["shops"] // 2):
            rows.append(evaluate(row, index, multiplier))
    return {"worlds_per_map": WORLDS, "simultaneous_intervals": family_size,
            "critical": multiplier, "practical_margin": study.MARGIN, "rows": rows}


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root)
    args = parser.parse_args()
    result = experiment(json.loads((root / "holdout-results.json").read_text(encoding="utf8")))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "pairing-sensitivity-results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    for gap, nonnegative in CONDITIONS:
        rows = [v for row in result["rows"] for v in row["variants"]
                if v["group_gap"] == gap and v["nonnegative_background"] == nonnegative]
        cells = sum(len(row["effects"]) for row in rows)
        print(f"Group gap {gap:.2f}, nonnegative work {nonnegative}: {len(rows)} map sets, {cells} graph configurations")
        for kind in ("sign", "practical"):
            print(kind, "full swap", sum(v[kind]["four"] for v in rows),
                  "partial from busier", sum(bool(v[kind]["two_from_busy"]) for v in rows),
                  "partial from quieter", sum(bool(v[kind]["two_from_quiet"]) for v in rows),
                  "either partial", sum(bool(v[kind]["two_from_busy"] or v[kind]["two_from_quiet"]) for v in rows))


if __name__ == "__main__":
    main()
