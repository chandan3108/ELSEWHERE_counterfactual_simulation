"""Export a playable shift from the recorded ELSEWHERE budget experiment."""
import argparse
import base64
import json
from pathlib import Path

import numpy as np

import budget_study as budget
import study


MARKER = "{{ELSEWHERE_SHIFT_DATA}}"
SPRITE = "{{ELSEWHERE_SHOP_SPRITE}}"
REFERENCE_SEED = 105701


def displayed_shift():
    """Choose a clear individual shift from the same reference used in the study."""
    first, second = budget.PRIMARY
    raw = study.draws(REFERENCE_SEED, budget.REFERENCE_PAIRS)
    without_worker, with_worker = study.prefix_pair(raw, first.family)
    graph = study.graph(first.family, first.layout)
    regular, _ = budget.late_inputs(raw, first)
    _, extended = budget.late_inputs(raw, second)
    control = study.simulate_tail(regular, without_worker, first.case, graph)
    leaves = study.simulate_tail(regular, with_worker, first.case, graph)
    stays = study.simulate_tail(extended, with_worker, second.case, graph)
    control_last, leaves_last, stays_last = [trace[:, -1].sum(axis=1) for trace in (control, leaves, stays)]
    early_benefit = without_worker.overloaded[:, -1].sum(axis=1) - with_worker.overloaded[:, -1].sum(axis=1)
    orders = (with_worker.orders >= 0).sum(axis=(1, 2))
    candidates = np.flatnonzero((early_benefit >= 2) & (orders >= 10) &
                                (leaves_last >= control_last + 2) & (stays_last <= control_last - 1))
    if not len(candidates):
        raise ValueError("The recorded experiment does not contain the featured kind of shift.")
    index = int(candidates[0])
    use = slice(index, index + 1)
    return index, trace_world(raw.take(use), regular.take(use), without_worker.take(use), control[use], graph, False, False), \
        trace_world(raw.take(use), regular.take(use), with_worker.take(use), leaves[use], graph, True, False), \
        trace_world(raw.take(use), regular.take(use), with_worker.take(use), stays[use], graph, True, True)


def trace_world(raw, regular, prefix, tail, adjacency, has_worker, keep_worker):
    """Read the model's orders and overload states, and reconstruct visible workload."""
    states = np.concatenate((prefix.overloaded[0], tail[0]), axis=0)
    weights = study.network_weights(adjacency)
    previous = np.zeros(study.NODES, dtype=bool)
    jobs = np.zeros(study.NODES, dtype=int)
    frames = []
    for step, overloaded in enumerate(states):
        worker = has_worker and (step < study.DUE or keep_worker)
        work = raw.work[0, step] if step < study.DUE else regular.work[0, step]
        ordinary = work + study.SPILLOVER * (previous @ weights)
        due = step >= study.DUE
        demand = ordinary + (budget.PRIMARY[0].case.load * jobs if due else 0)
        capacity = raw.capacity[0].copy()
        capacity[0] += study.AID if worker else 0
        np.testing.assert_array_equal(demand > capacity, overloaded)

        routes = []
        if step < study.ORDERS_CLOSE:
            pairs = prefix.orders[0, step].tolist()
            for sender, receiver in enumerate(pairs):
                if receiver >= 0:
                    routes.append([sender, receiver])
                    jobs[receiver] += 1
        pressure = []
        if due:
            for target in np.flatnonzero(overloaded & ~previous):
                sources = np.flatnonzero(adjacency[target] & previous)
                if len(sources):
                    pressure.append([int(sources[0]), int(target)])
        frames.append({
            "worker": worker, "behind": overloaded.tolist(), "routes": routes, "pressure": pressure[:4],
            "jobs": jobs.tolist(), "percent": np.maximum(0, np.rint(100 * demand / capacity)).astype(int).tolist(),
            "count": int(overloaded.sum()),
        })
        previous = overloaded
    np.testing.assert_array_equal(jobs, prefix.pending[0].sum(axis=0))
    return frames


def main():
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=directory / "PLAY-ELSEWHERE.html")
    args = parser.parse_args()
    index, baseline, leaves, stays = displayed_shift()
    assert leaves[:study.DUE] == stays[:study.DUE]
    report = json.loads((directory / "budget-results.json").read_text(encoding="utf8"))
    same = report["matched"]
    summaries = {mode: data["series"][-1] for mode, data in (("leaves", same["end"]), ("stays", same["continue"]))}
    example = {
        "world": index, "steps": study.ROUNDS, "due": study.DUE, "shops": study.NODES,
        "referencePairs": report["referencePairs"],
        "normal": baseline, "leaves": leaves, "stays": stays, "study": summaries,
    }
    template = (directory / "shift.template.html").read_text(encoding="utf8")
    graphic = base64.b64encode((directory / "print-shop.webp").read_bytes()).decode("ascii")
    assert template.count(MARKER) == template.count(SPRITE) == 1
    output = template.replace(MARKER, json.dumps(example, separators=(",", ":"), allow_nan=False))
    output = output.replace(SPRITE, graphic)
    args.output.write_text(output, encoding="utf8")
    print(f"Matched world {index}, checkpoint {baseline[study.DUE-1]['count']} versus "
          f"{leaves[study.DUE-1]['count']}, closing {baseline[-1]['count']}, "
          f"{leaves[-1]['count']}, {stays[-1]['count']}.")
    print(args.output)


if __name__ == "__main__":
    main()
