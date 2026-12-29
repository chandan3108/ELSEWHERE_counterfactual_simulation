"""Controlled network experiment and offline ELSEWHERE demo builder.

Run with Python 3 and NumPy. Each decision uses simulated shop updates
as its cost unit.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


NODES = 16
GROUP = NODES // 2
ROUNDS = 14
ORDERS_CLOSE = 6
DUE = 8
AID = 0.37
SPILLOVER = 0.41
MARGIN = 0.005
LOADS = (0.0, 0.175, 0.28)
REFERENCE_PAIRS = 8192
TRAIN_PAIRS = 1024
RISK_PAIRS = 768
BLOCKS = 8
PREFIX_PAIRS = 112
FINISH_PAIRS = 42
FULL_PAIRS = (PREFIX_PAIRS * DUE + FINISH_PAIRS * (ROUNDS - DUE)) // ROUNDS
T95 = 2.364624251
TRIALS = 18
REPLAYS = (20261212, 20261213, 20261214, 20261215, 20261216, 20261217)
DATA_MARKER = "{{ELSEWHERE_STUDY_DATA}}"


@dataclass(frozen=True)
class Case:
    family: str
    schedule: str
    load: float
    layout: int


@dataclass(frozen=True)
class Inputs:
    capacity: np.ndarray
    work: np.ndarray
    order: np.ndarray
    partner: np.ndarray

    def take(self, rows):
        return Inputs(self.capacity[rows], self.work[rows], self.order[rows], self.partner[rows])


@dataclass(frozen=True)
class Prefix:
    overloaded: np.ndarray
    pending: np.ndarray
    last_load: np.ndarray
    orders: np.ndarray

    def take(self, rows):
        return Prefix(self.overloaded[rows], self.pending[rows], self.last_load[rows], self.orders[rows])


def graph(family, layout):
    """Swap two local edges for two cross-group edges with the same endpoints."""
    adjacent = np.zeros((NODES, NODES), dtype=bool)
    for a in range(NODES):
        for b in range(a + 1, NODES):
            if a // GROUP != b // GROUP:
                continue
            distance = min(b - a, GROUP - (b - a))
            connected = distance in (1, 2) if family == "ring" else (b - a) % 2 == 1
            adjacent[a, b] = adjacent[b, a] = connected
    for a, b in ((layout, layout + 1), (GROUP + layout, GROUP + layout + 1)):
        adjacent[a, b] = adjacent[b, a] = False
    for a in (layout, layout + 1):
        adjacent[a, a + GROUP] = adjacent[a + GROUP, a] = True
    return adjacent


def draws(seed, size):
    rng = np.random.default_rng(seed)
    capacity = rng.uniform(.28, .52, (size, NODES))
    capacity[:, GROUP:] += .025
    shape = (size, ROUNDS, NODES)
    return Inputs(capacity, rng.normal(.28, .14, shape), rng.random(shape), rng.random(shape))


def network_weights(adjacency):
    return (adjacency / adjacency.sum(axis=1, keepdims=True)).T


def simulate_prefix(inputs, family, aid_amount):
    adjacency = graph(family, 0)
    weights = network_weights(adjacency)
    neighbors = np.nonzero(adjacency)[1].reshape(NODES, 4)
    requests = np.array([.50] * GROUP + [.26] * GROUP)
    aid = np.zeros(NODES)
    aid[0] = aid_amount
    count = len(inputs.capacity)
    pending = np.zeros((count, 2, NODES), dtype=int)
    past = np.zeros((count, DUE, NODES), dtype=bool)
    order_log = np.full((count, ORDERS_CLOSE, NODES), -1, dtype=int)
    previous = np.zeros((count, NODES), dtype=bool)

    for turn in range(DUE):
        load = inputs.work[:, turn] + SPILLOVER * (np.einsum("bi,ij->bj", previous, weights)) - aid
        previous = load > inputs.capacity
        past[:, turn] = previous
        if turn < ORDERS_CLOSE:
            partner = neighbors[np.arange(NODES), (4 * inputs.partner[:, turn]).astype(int)]
            busy = np.take_along_axis(previous, partner, axis=1)
            accepted = (inputs.order[:, turn] < requests) & ~previous & ~busy
            batch, shop = np.nonzero(accepted)
            order_log[batch, turn, shop] = partner[batch, shop]
            np.add.at(pending[:, int(turn >= 3)], (batch, partner[batch, shop]), 1)
    return Prefix(past, pending, load, order_log)


def simulate_tail(inputs, prefix, case, adjacency):
    """Run only the supplied rows beyond the checkpoint."""
    previous = prefix.overloaded[:, -1]
    weights = network_weights(adjacency)
    trace = np.zeros((len(inputs.capacity), ROUNDS - DUE, NODES), dtype=bool)
    for turn in range(DUE, ROUNDS):
        work_due = prefix.pending[:, 0].copy()
        if case.schedule == "single" or turn >= DUE + 2:
            work_due += prefix.pending[:, 1]
        load = inputs.work[:, turn] + SPILLOVER * (np.einsum("bi,ij->bj", previous, weights)) + case.load * work_due
        previous = load > inputs.capacity
        trace[:, turn - DUE] = previous
    return trace


def paired_tail(inputs, prefixes, case, adjacency, rows=None):
    if rows is not None:
        inputs = inputs.take(rows)
        prefixes = tuple(prefix.take(rows) for prefix in prefixes)
    base, aid = (simulate_tail(inputs, prefix, case, adjacency) for prefix in prefixes)
    return (aid.sum(axis=2) - base.sum(axis=2)) / NODES


def prefix_pair(inputs, family):
    return simulate_prefix(inputs, family, 0.0), simulate_prefix(inputs, family, AID)


def observations(inputs, prefixes, case, adjacency):
    base, aid = prefixes
    count = len(inputs.capacity)
    # Both methods can see the individual shops and promised work at lock.
    shop = [
        inputs.capacity, base.last_load, aid.last_load,
        base.overloaded.mean(axis=1), aid.overloaded.mean(axis=1),
        base.pending.reshape(count, -1), aid.pending.reshape(count, -1),
        np.full((count, 1), case.load),
    ]
    # The extra inputs use the layout planned for the work-due phase.
    bridge = np.r_[adjacency[:GROUP, GROUP:].any(axis=1), adjacency[GROUP:, :GROUP].any(axis=1)]
    weights = network_weights(adjacency)
    surrounding_work = []
    for state in prefixes:
        due = state.pending.sum(axis=1) * case.load
        linked_due = np.einsum("bi,ij->bj", due, weights)
        neighbor_busy = np.einsum("bi,ij->bj", state.overloaded[:, -1], weights)
        margin = inputs.capacity - state.last_load
        surrounding_work += [
            linked_due, neighbor_busy, (linked_due * (margin < .10)).mean(axis=1, keepdims=True),
            due[:, bridge].sum(axis=1, keepdims=True),
        ]
    local = np.concatenate(shop, axis=1)
    return local, np.concatenate([local, *surrounding_work], axis=1)


@dataclass(frozen=True)
class Ridge:
    center: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    offset: float

    def __call__(self, x):
        return np.einsum("bi,i->b", (x - self.center) / self.scale, self.weights) + self.offset


def fit(x, y):
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-8)
    z = (x - center) / scale
    offset = float(y.mean())
    gram = np.einsum("bi,bj->ij", z, z) + len(x) * .04 * np.eye(z.shape[1])
    weights = np.linalg.solve(gram, np.einsum("bi,b->i", z, y - offset))
    return Ridge(center, scale, weights, offset)


def development_set(seed, size):
    tensors = [[], []]
    targets = []
    conditions = [(layout, load) for layout in (0, 2) for load in LOADS]
    for index, (layout, load) in enumerate(conditions):
        case = Case("ring", "single", load, layout)
        inputs = draws(seed + index, size)
        prefixes = prefix_pair(inputs, case.family)
        adjacency = graph(case.family, case.layout)
        for store, values in zip(tensors, observations(inputs, prefixes, case, adjacency)):
            store.append(values)
        targets.append(paired_tail(inputs, prefixes, case, adjacency)[:, -1])
    return [np.concatenate(blocks) for blocks in tensors], np.concatenate(targets)


def calibrate():
    features, y = development_set(80100, TRAIN_PAIRS)
    risk_features, risk_y = development_set(80200, RISK_PAIRS)
    predictors = [fit(x, y) for x in features]
    risks = [
        fit(x, np.log((risk_y - np.clip(predictor(x), -1, 1)) ** 2 + .00003))
        for x, predictor in zip(risk_features, predictors)
    ]
    return predictors, risks


def sample_strata(rows, risk, rng):
    """Fixed-size stratification with positive inclusion in every group."""
    strata = np.array_split(rows[np.argsort(risk[rows], kind="stable")], 4)
    allocation = np.full(len(strata), 2)
    weight = np.array([len(s) ** 2 * np.mean(risk[s]) for s in strata])
    capacity = np.array([len(s) for s in strata])
    for _ in range(FINISH_PAIRS - int(allocation.sum())):
        gain = np.where(allocation < capacity, weight / (allocation * (allocation + 1)), -1)
        allocation[np.argmax(gain)] += 1
    samples = [rng.choice(s, count, replace=False) for s, count in zip(strata, allocation)]
    weights = [np.full(count, len(s) / (len(rows) * count)) for s, count in zip(strata, allocation)]
    return np.concatenate(samples), np.concatenate(weights)


def interval(values, scale):
    values = np.asarray(values)
    mean = values.mean(axis=0)
    radius = scale * values.std(axis=0, ddof=1) / np.sqrt(len(values))
    return np.stack((mean, mean - radius, mean + radius), axis=-1)


def verdict(result):
    _, low, high = result
    if high < -MARGIN:
        return "Helps"
    if low > MARGIN:
        return "Harms"
    if low >= -MARGIN and high <= MARGIN:
        return "Within margin"
    return "Unclear"


def reference_case(family, schedule, load):
    inputs = draws(90300 + int(family == "mesh"), REFERENCE_PAIRS)
    prefixes = prefix_pair(inputs, family)
    base, aid = prefixes
    early = (aid.overloaded.sum(axis=2) - base.overloaded.sum(axis=2)) / NODES
    tails = [
        paired_tail(inputs, prefixes, Case(family, schedule, load, layout), graph(family, layout))
        for layout in (0, 4)
    ]
    series = [interval(np.concatenate((early, tail), axis=1), 1.96).tolist() for tail in tails]
    interaction = interval(tails[0][:, -1] - tails[1][:, -1], 1.96).tolist()
    return {
        "family": family, "schedule": schedule, "load": load, "series": series,
        "verdicts": [verdict(history[-1]) for history in series],
        "contrast": interaction,
    }


def selective_estimate(inputs, prefixes, case, adjacency, prediction, risk, rng):
    rows = np.arange(BLOCKS * PREFIX_PAIRS).reshape(BLOCKS, PREFIX_PAIRS)
    samples, weights = [], []
    for block in rows:
        if risk is None:
            samples.append(rng.choice(block, FINISH_PAIRS, replace=False))
            weights.append(np.full(FINISH_PAIRS, 1 / FINISH_PAIRS))
        else:
            picked, weighted = sample_strata(block, risk, rng)
            samples.append(picked)
            weights.append(weighted)
    selected = np.concatenate(samples)
    outcomes = paired_tail(inputs, prefixes, case, adjacency, selected)[:, -1]
    residual = (outcomes - prediction[selected]).reshape(BLOCKS, FINISH_PAIRS)
    return interval(prediction[rows].mean(axis=1) + np.sum(residual * weights, axis=1), T95)


def benchmark(references, trials, *, prepare_inputs=None, prepare_prefixes=None, seed_base=92000):
    predictors, risks = calibrate()
    names = ("Full runs", "Random selection", "Selection from shop states", "Selection with links")
    rows = []
    blocks = np.arange(BLOCKS * PREFIX_PAIRS).reshape(BLOCKS, PREFIX_PAIRS)
    for case_index, ref in enumerate(references):
        for layout_index, layout in enumerate((0, 4)):
            case = Case(ref["family"], ref["schedule"], ref["load"], layout)
            adjacency = graph(case.family, case.layout)
            for attempt in range(trials):
                seed = seed_base + ref.get('seed_group', case_index) * 100 + attempt
                inputs = draws(seed, BLOCKS * PREFIX_PAIRS)
                if prepare_inputs is not None:
                    inputs = prepare_inputs(inputs, ref)
                prefixes = prefix_pair(inputs, case.family)
                if prepare_prefixes is not None:
                    prefixes = prepare_prefixes(prefixes, ref, seed)
                features = observations(inputs, prefixes, case, adjacency)
                predictions = [np.clip(model(x), -1, 1) for x, model in zip(features, predictors)]
                priorities = [np.exp(np.clip(model(x), -18, 0)) for x, model in zip(features, risks)]
                full = paired_tail(inputs, prefixes, case, adjacency, blocks[:, :FULL_PAIRS].ravel())[:, -1]
                summaries = [interval(full.reshape(BLOCKS, FULL_PAIRS).mean(axis=1), T95)]
                for index, (source, risk) in enumerate(((0, None), (0, priorities[0]), (1, priorities[1]))):
                    rng = np.random.default_rng(seed * 7 + index)
                    summaries.append(selective_estimate(inputs, prefixes, case, adjacency, predictions[source], risk, rng))
                goal = ref["series"][layout_index][-1][0]
                for name, estimate in zip(names, summaries):
                    tags = {key: ref[key] for key in ("weather", "background", "fatigue") if key in ref}
                    rows.append({
                        **tags, "family": case.family, "schedule": case.schedule, "load": case.load, "layout": layout,
                        "attempt": attempt, "method": name, "reference": goal,
                        "reference_verdict": ref["verdicts"][layout_index], "estimate": estimate.tolist(),
                        "verdict": verdict(estimate),
                    })

    budget = 2 * NODES * BLOCKS * (PREFIX_PAIRS * DUE + FINISH_PAIRS * (ROUNDS - DUE))
    return {"table": summarize_decisions(rows), "trials": trials, "budget": budget, "rows": rows,
            "development_pairs": 6 * (TRAIN_PAIRS + RISK_PAIRS)}


def summarize_decisions(rows):
    names = dict.fromkeys(row["method"] for row in rows)
    table = []
    for name in names:
        subset = [r for r in rows if r["method"] == name]
        scored = [r for r in subset if r["reference_verdict"] != "Unclear"]
        table.append({
            "method": name,
            "mae": float(np.mean([abs(r["estimate"][0] - r["reference"]) for r in subset])),
            "mean_width": float(np.mean([r["estimate"][2] - r["estimate"][1] for r in subset])),
            "covers_reference": sum(r["estimate"][1] <= r["reference"] <= r["estimate"][2] for r in subset),
            "total": len(subset), "scored": len(scored),
            "correct": sum(r["verdict"] == r["reference_verdict"] for r in scored),
            "wrong": sum(r["verdict"] not in ("Unclear", r["reference_verdict"]) for r in scored),
            "unclear": sum(r["verdict"] == "Unclear" for r in scored),
        })
    return table


def replay_data():
    result = []
    for seed in REPLAYS:
        x = draws(seed, 1)
        result.append({"seed": seed, "capacity": x.capacity[0].tolist(), "work": x.work[0].tolist(),
                       "order": x.order[0].tolist(), "partner": x.partner[0].tolist()})
    return result


def check_design():
    inputs = draws(900, 96)
    for family in ("ring", "mesh"):
        layouts = [graph(family, start) for start in (0, 2, 4)]
        for adjacency in layouts:
            assert np.array_equal(adjacency, adjacency.T)
            assert not np.any(np.diag(adjacency)) and np.all(adjacency.sum(axis=1) == 4)
            assert np.count_nonzero(adjacency[:GROUP, GROUP:]) == 2
        assert not np.array_equal(layouts[0], layouts[2])
        prefixes = prefix_pair(inputs, family)
        for record in prefixes:
            assert record.pending.sum() == np.count_nonzero(record.orders >= 0)
        case = Case(family, "single", .175, 0)
        whole = paired_tail(inputs, prefixes, case, layouts[0])
        picked = np.array([20, 2, 12])
        np.testing.assert_array_equal(paired_tail(inputs, prefixes, case, layouts[0], picked), whole[picked])
        null = (prefixes[0], prefixes[0])
        assert np.all(paired_tail(inputs, null, case, layouts[0]) == 0)
        no_load = Case(family, "single", 0, 0)
        assert np.all(paired_tail(inputs, prefixes, no_load, layouts[0]) <= 0)
    rows = np.arange(PREFIX_PAIRS)
    picked, weights = sample_strata(rows, np.linspace(.01, .1, len(rows)), np.random.default_rng(31))
    assert len(set(picked)) == FINISH_PAIRS and np.isclose(weights.sum(), 1)
    assert FULL_PAIRS * ROUNDS == PREFIX_PAIRS * DUE + FINISH_PAIRS * (ROUNDS - DUE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=TRIALS)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("trials must be at least one")
    check_design()
    configurations = (("ring", "single"), ("ring", "staggered"), ("mesh", "single"))
    references = [reference_case(family, schedule, load) for family, schedule in configurations for load in LOADS]
    selection = benchmark(references[3:], args.trials)
    result = {
        "cases": references, "selection": selection, "margin": MARGIN, "referencePairs": REFERENCE_PAIRS,
        "constants": {"shops": NODES, "group": GROUP, "rounds": ROUNDS, "due": DUE,
                      "ordersClose": ORDERS_CLOSE, "aid": AID, "spillover": SPILLOVER, "loadOptions": LOADS},
        "graphs": {family: [np.argwhere(np.triu(graph(family, change), k=1)).tolist() for change in (0, 4)]
                   for family in ("ring", "mesh")},
        "replays": replay_data(),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    view = {**result, "selection": {k: value for k, value in selection.items() if k != "rows"}}
    template = Path(__file__).with_name("demo.template.html").read_text(encoding="utf-8")
    assert template.count(DATA_MARKER) == 1
    (args.output / "ELSEWHERE.html").write_text(
        template.replace(DATA_MARKER, json.dumps(view, separators=(",", ":"), allow_nan=False)), encoding="utf-8")
    public_data = {k: value for k, value in result.items() if k != "replays"}
    (args.output / "results.json").write_text(json.dumps(public_data, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    for case in references:
        end = ", ".join(f"{100 * series[-1][0]:+.3f} pp" for series in case["series"])
        delta = ", ".join(f"{100 * d:+.3f}" for d in case["contrast"])
        print(f"{case['family']:4} {case['schedule']:9} {case['load']:.3f}: {end} | near minus far (pp) {delta}")
    print(f"\n{selection['budget']:,} shop updates per decision for all four methods")
    for method in selection["table"]:
        print(f"{method['method']:27} MAE {100 * method['mae']:.3f} pp; "
              f"{method['correct']} correct, {method['wrong']} wrong, {method['unclear']} unclear "
              f"of {method['scored']} scored decisions")


if __name__ == "__main__":
    main()
