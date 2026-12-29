"""Structural sensitivity test with positive work and explicit queue conservation.

The graph and workload grid is specified before looking at outcomes. All cases
are reported. The threshold model and its replay are a separate experiment.
"""
import argparse
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
from statistics import NormalDist
from unittest.mock import patch

import numpy as np

import holdout_study as holdout
import placement_study as placement
import study


SIZES = (16, 32, 64)
DEGREES = ("regular", "irregular")
MAPS_PER_CELL = 6
WORLDS = 8192
GRAPH_SEED = 183_101
EVENT_SEED = 193_101
PROFILE_SEED = 203_101
OPEN = 8
BOOKING_STEPS = 6
LATE = 8
CAPACITY_RANGE = (.85, 1.15)
STAFF = .35
QUOTE = .15
OFFER_PROBABILITY = .40
OPEN_MEAN = .85
LATE_MEAN = .80
RECEIVER_DIFFERENCE = .18
ORDER_SIZES = (.75, 1.50)
RELEASES = ("two_batches", "spread")
PROFILES = ("balanced", "aligned", "shuffled")
GROUP_GAPS = ("origin_busier", "receivers_busier")
GAP = .24
MARGIN = .01
PERSISTENCE = ("late_average", "closing")


@dataclass(frozen=True)
class Tape:
    capacity: np.ndarray
    opening: np.ndarray
    late_factors: np.ndarray
    offers: np.ndarray
    order_effort: np.ndarray
    partner_draw: np.ndarray
    release_draw: np.ndarray


@dataclass(frozen=True)
class Prefix:
    booked: np.ndarray
    queue: np.ndarray
    average: np.ndarray
    production: np.ndarray


@dataclass(frozen=True)
class Tail:
    average: np.ndarray
    closing: np.ndarray
    production: np.ndarray
    series: np.ndarray


def tape(index, nodes, worlds, textile=None):
    random = np.random.default_rng(EVENT_SEED + index)
    event_shape = BOOKING_STEPS, worlds, nodes
    capacity = random.uniform(*CAPACITY_RANGE, (worlds, nodes))
    opening = random.gamma(8., OPEN_MEAN / 8., (OPEN, worlds, nodes))
    late = random.gamma(8., 1. / 8., (LATE, worlds, nodes))
    offers = random.random(event_shape) < OFFER_PROBABILITY
    order_effort = random.gamma(4., .25, event_shape)
    partner_draw = random.random(event_shape)
    release_draw = random.integers(0, 4, event_shape)
    if textile is not None:
        counts = np.array([r["jobs"] for r in textile["families"]])
        durations = np.array([r["processing_time"] for r in textile["families"]])
        normalized = durations / np.average(durations, weights=counts)
        breaks = (counts.cumsum() / counts.sum())[:-1]
        # The shape-four gamma CDF gives common quantiles for both effort laws.
        z = 4 * order_effort
        uniform = 1 - np.exp(-z) * (1 + z + z**2 / 2 + z**3 / 6)
        order_effort = normalized[np.searchsorted(breaks, uniform)]
    return Tape(capacity, opening, late, offers, order_effort, partner_draw, release_draw)


def capacities(events, helped):
    capacity = events.capacity.copy()
    capacity[:, 0] += STAFF * helped
    return capacity


def serve(queue, arrivals, capacity):
    ready = queue + arrivals
    completed = np.minimum(ready, capacity)
    return ready - completed, completed


def open_shift(events, helped):
    capacity = capacities(events, helped)
    queue = np.zeros_like(capacity)
    total = np.zeros(len(queue))
    completed = np.zeros_like(total)
    booked = np.zeros_like(events.offers)
    for step, arriving in enumerate(events.opening):
        queue, cleared = serve(queue, arriving, capacity)
        completed += cleared.sum(axis=1)
        total += queue.mean(axis=1)
        if step < BOOKING_STEPS:
            # Quoting uses spare staff time after serving ready work.
            booked[step] = events.offers[step] & (capacity - cleared >= QUOTE)
            assert np.all(cleared + QUOTE * booked[step] <= capacity + 1e-12)
    np.testing.assert_allclose(completed + queue.sum(axis=1), events.opening.sum(axis=(0, 2)), atol=1e-10)
    return Prefix(booked, queue, total / OPEN, completed)


def maps(index, nodes, degrees):
    random = np.random.default_rng(GRAPH_SEED + index)
    half = nodes // 2
    with patch.multiple(study, NODES=nodes, GROUP=half):
        left, right = holdout.maps(random, 4)
    if degrees == "irregular":
        groups = np.arange(nodes) // half
        eligible = np.argwhere(np.triu((groups[:, None] == groups[None]) & ~left, 1))
        a, b = eligible[random.choice(len(eligible), nodes // 2, replace=False)].T
        for adjacency in (left, right):
            adjacency[a, b] = adjacency[b, a] = True
        assert len(np.unique(left.sum(axis=0))) > 1
    np.testing.assert_array_equal(left[:half, :half], right[:half, :half])
    np.testing.assert_array_equal(left[half:, half:], right[half:, half:])
    for axis in (0, 1):
        np.testing.assert_array_equal(left[:half, half:].sum(axis=axis), right[:half, half:].sum(axis=axis))
    assert left[:half, half:].sum() == 8 and left[0, half:].sum() == right[0, half:].sum() == 4
    return left, right


def workload_profiles(index, graphs, using_gaps):
    random = np.random.default_rng(PROFILE_SEED + index)
    nodes = len(graphs[0])
    half = nodes // 2
    aligned = np.full(half, -RECEIVER_DIFFERENCE)
    busier, quieter = (g[0, half:] for g in graphs)
    assert not (busier & quieter).any()
    aligned[busier] = RECEIVER_DIFFERENCE
    spare = random.permutation(np.flatnonzero(~(busier | quieter)))
    aligned[spare[:len(spare) // 2]] = RECEIVER_DIFFERENCE
    if using_gaps:
        for profile, offset in zip(GROUP_GAPS, (GAP / 2, -GAP / 2)):
            yield profile, LATE_MEAN + np.r_[np.full(half, offset), aligned - offset]
    else:
        for profile, shift in zip(PROFILES, (np.zeros(half), aligned, random.permutation(aligned))):
            yield profile, LATE_MEAN + np.r_[np.zeros(half), shift]


def dispatch(events, prefix, adjacency, timing):
    worlds, nodes = events.capacity.shape
    step, run, origin = np.nonzero(prefix.booked)
    degrees = adjacency.sum(axis=1)
    neighbors = np.full((nodes, degrees.max()), -1)
    for shop, row in enumerate(adjacency):
        neighbors[shop, :degrees[shop]] = np.flatnonzero(row)
    rank = (events.partner_draw[step, run, origin] * degrees[origin]).astype(int)
    destination = neighbors[origin, rank]
    assert (destination >= 0).all() and adjacency[origin, destination].all()
    release = (step // 3) * 2 if timing == "two_batches" else events.release_draw[step, run, origin]
    amount = events.order_effort[step, run, origin]
    arrivals = np.zeros((LATE, worlds, nodes))
    np.add.at(arrivals, (release, run, destination), amount)
    np.testing.assert_allclose(arrivals.sum(axis=(0, 2)), (prefix.booked * events.order_effort).sum(axis=(0, 2)),
                               atol=1e-10)
    return arrivals


def close_shift(native, orders, prefix, capacity, order_effort, *, queue_ceiling=None):
    queue = prefix.queue
    completed = np.zeros(len(queue))
    series = []
    for step, (arriving, released) in enumerate(zip(native, orders)):
        queue, cleared = serve(queue, arriving + order_effort * released, capacity)
        assert np.all(queue >= 0.) and np.all(cleared >= 0.) and np.all(cleared <= capacity)
        if queue_ceiling is not None:
            assert np.all(queue <= queue_ceiling[step] + 1e-12)
        series.append(queue)
        completed += cleared.sum(axis=1)
    np.testing.assert_allclose(completed + queue.sum(axis=1),
                               prefix.queue.sum(axis=1) + native.sum(axis=(0, 2)) +
                               order_effort * orders.sum(axis=(0, 2)), atol=1e-10)
    trace = np.stack(series)
    return Tail(trace.mean(axis=(0, 2)), queue.mean(axis=1), completed, trace)


def summarize(base, helped, prefixes, critical, nodes):
    late_series = (helped.series - base.series).mean(axis=2)
    return {
        "late_average": study.interval(helped.average - base.average, critical).tolist(),
        "closing": study.interval(helped.closing - base.closing, critical).tolist(),
        "work_completed": study.interval((helped.production - base.production +
                                           prefixes[1].production - prefixes[0].production) / nodes, 1.96).tolist(),
        "late_series": study.interval(late_series.T, 1.96).tolist(),
    }


def evaluate(index, nodes, degrees, worlds, critical, textile, using_gaps):
    graphs = maps(index, nodes, degrees)
    events = tape(index, nodes, worlds, textile)
    prefixes = (open_shift(events, False), open_shift(events, True))
    caps = (capacities(events, False), capacities(events, True))
    assert np.all(prefixes[1].queue <= prefixes[0].queue + 1e-12)
    assert np.all(prefixes[0].booked <= prefixes[1].booked)
    variants = []
    control = None
    profiles = list(workload_profiles(index, graphs, using_gaps))
    timings = RELEASES[:1] if using_gaps else RELEASES
    for timing in timings:
        graph_orders = [tuple(dispatch(events, p, g, timing) for p in prefixes) for g in graphs]
        for profile, rates in profiles:
            native = events.late_factors * rates
            assert np.all(native > 0.)
            for size in ORDER_SIZES:
                results = []
                for index_map, streams in enumerate(graph_orders):
                    base, helped = [close_shift(native, work, p, cap, size)
                                    for work, p, cap in zip(streams, prefixes, caps)]
                    results.append(summarize(base, helped, prefixes, critical, nodes))
                    if index_map == 0 and timing == RELEASES[0] and profile == (GROUP_GAPS[0] if using_gaps else "aligned") and size == ORDER_SIZES[-1]:
                        fixed = close_shift(native, streams[0], prefixes[1], caps[1], size, queue_ceiling=base.series)
                        control = study.interval(fixed.average - base.average, 1.96).tolist()
                variants.append({"release": timing, "workloads": profile, "order_effort_mean": size,
                                 "layouts": results})
    first, second = prefixes
    extra_accepted = (second.booked.astype(np.int8) - first.booked).sum(axis=(0, 2))
    return {"shops": nodes, "degrees": degrees, "graph_seed": GRAPH_SEED + index,
            "world_seed": EVENT_SEED + index, "profile_seed": PROFILE_SEED + index,
            "edges": [placement.columns(graph) for graph in graphs], "control_matched_bookings": control,
            "opening_queue": study.interval(second.average - first.average, 1.96).tolist(),
            "additional_bookings": study.interval(extra_accepted, 1.96).tolist(),
            "variants": variants}


def experiment(worlds, textile=None, using_gaps=False):
    design = list(product(SIZES, DEGREES, range(MAPS_PER_CELL)))
    workload_designs = len(GROUP_GAPS) if using_gaps else len(RELEASES) * len(PROFILES)
    intervals = len(design) * workload_designs * len(ORDER_SIZES) * 2 * len(PERSISTENCE)
    critical = NormalDist().inv_cdf(1 - .05 / (2 * intervals))
    rows = []
    for i, (nodes, degrees, _) in enumerate(design):
        rows.append(evaluate(i, nodes, degrees, worlds, critical, textile, using_gaps))
        if (i + 1) % MAPS_PER_CELL == 0:
            print(f"Capacity and work conserved on all {i + 1}/{len(design)} map pairs", flush=True)
    return {"worlds_per_map": worlds, "simultaneous_intervals": intervals, "critical": critical, "margin": MARGIN,
            "opening_steps": OPEN, "late_steps": LATE, "staff_capacity": STAFF, "quote_cost": QUOTE,
            "offer_probability": OFFER_PROBABILITY, "base_capacity_range": CAPACITY_RANGE,
            "work_means": [OPEN_MEAN, LATE_MEAN], "receiver_difference": RECEIVER_DIFFERENCE,
            "order_effort_profile": textile if textile else "unit-mean gamma with shape four",
            "absolute_group_work_gap": GAP if using_gaps else 0.,
            "rows": rows}


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root)
    parser.add_argument("--worlds", type=int, default=WORLDS, help="paired draws per map; practical runs use 8192")
    parser.add_argument("--textile", action="store_true", help="use published textile job-family processing times")
    parser.add_argument("--group-gaps", action="store_true", help="test both directions of group workload imbalance")
    args = parser.parse_args()
    if args.worlds < 2:
        parser.error("at least two worlds are needed for an interval")
    textile = json.loads((root / "textile-order-profile.json").read_text(encoding="utf8")) if args.textile else None
    result = experiment(args.worlds, textile, args.group_gaps)
    args.output.mkdir(parents=True, exist_ok=True)
    prefix = "queue-textile" if args.textile else "queue"
    result_name = prefix + ("-gap-results.json" if args.group_gaps else "-results.json")
    (args.output / result_name).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    profiles = GROUP_GAPS if args.group_gaps else PROFILES
    timings = RELEASES[:1] if args.group_gaps else RELEASES
    for workload, order_effort, timing in product(profiles, ORDER_SIZES, timings):
        cases = [v for row in result["rows"] for v in row["variants"]
                 if (v["workloads"], v["order_effort_mean"], v["release"]) == (workload, order_effort, timing)]
        flips = []
        for measure in PERSISTENCE:
            values = [[arm[measure] for arm in v["layouts"]] for v in cases]
            flips.append([sum(holdout.classify(row, margin) for row in values) for margin in (0., MARGIN)])
        print(workload, order_effort, timing, "late mean / closing: sign and practical reversals", flips)


if __name__ == "__main__":
    main()
