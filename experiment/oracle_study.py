"""Estimate how much closing-outcome variance a complete checkpoint can explain."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np

import budget_study as budget
from checkpoint_study import COUNTS
import fatigue_study as fatigue
import study
import topology_study as topology


PREFIXES = 2048
CONTINUATIONS = 32
PREFIX_SEED = 122700
TAIL_SEED = 128700


def lock_stream(history, fresh, cutoff, continuations):
    """Use one realized history and independent future events in each group."""
    shape = (len(history), continuations, *history.shape[1:])
    fresh.reshape(shape)[:, :, :cutoff] = history[:, None, :cutoff]
    return fresh


def sample_endings(future, cutoff, prefixes, continuations, prefix_seed, tail_seed, *, layout=None):
    history = study.draws(prefix_seed, prefixes)
    fresh = study.draws(tail_seed, prefixes * continuations)
    raw = replace(
        fresh,
        capacity=np.repeat(history.capacity, continuations, axis=0),
        work=lock_stream(history.work, fresh.work, cutoff, continuations),
        order=lock_stream(history.order, fresh.order, cutoff, continuations),
        partner=lock_stream(history.partner, fresh.partner, cutoff, continuations),
    )
    observed = study.prefix_pair(raw, future.family)
    if future.fatigue == "on":
        prior_coins = fatigue.refusal_draws(prefix_seed, prefixes)
        later_coins = fatigue.refusal_draws(tail_seed, prefixes * continuations)
        coins = lock_stream(prior_coins, later_coins, cutoff, continuations)
        observed = tuple(fatigue.apply_fatigue(prefix, coins) for prefix in observed)

    for arm in observed:
        order_history = arm.orders[:, :cutoff].reshape(prefixes, continuations, -1)
        load_history = arm.overloaded[:, :cutoff].reshape(prefixes, continuations, -1)
        assert np.all(order_history == order_history[:, :1])
        assert np.all(load_history == load_history[:, :1])
    if layout is None:
        inputs = budget.late_inputs(raw, future)
        adjacency = study.graph(future.family, future.layout)
        case = future.case
    else:
        inputs = topology.late_work(raw, topology.SLACK, topology.CONTRAST)
        adjacency = layout
        case = replace(future.case, load=topology.ORDER_LOAD)
    tails = tuple(study.simulate_tail(branch, arm, case, adjacency)
                  for branch, arm in zip(inputs, observed))
    for tail in tails:
        prior = tail[:, :max(0, cutoff - study.DUE)].reshape(prefixes, continuations, -1)
        assert np.all(prior == prior[:, :1])
    delta = (tails[1][:, -1].sum(axis=1) - tails[0][:, -1].sum(axis=1)) / study.NODES
    return delta.reshape(prefixes, continuations)


def variance_explained(outcomes, critical):
    prefix_mean = outcomes.mean(axis=1)
    mean = prefix_mean.mean()
    prefix_second = (outcomes ** 2).mean(axis=1)
    prefix_noise = outcomes.var(axis=1, ddof=1)
    noise = prefix_noise.mean()
    # Correct the small plug-in bias in the variance of the marginal outcomes.
    total = prefix_second.mean() - mean ** 2 + prefix_mean.var(ddof=1) / len(outcomes)
    explained = 1 - noise / total

    # The independent observations for this delta approximation are prefixes.
    total_influence = prefix_second - prefix_second.mean() - 2 * mean * (prefix_mean - mean)
    influence = -(prefix_noise - noise) / total + noise * total_influence / total ** 2
    standard_error = influence.std(ddof=1) / np.sqrt(len(outcomes))
    return {"total_variance": float(total), "future_variance": float(noise),
            "variance_explained": float(explained), "standard_error": float(standard_error),
            "approximate_upper": float(min(1.0, explained + critical * standard_error))}


def experiment(prefixes, continuations):
    futures = tuple(budget.held_out())
    tests = len(futures) * len(COUNTS) + len(topology.PRIMARY)
    critical = NormalDist().inv_cdf(1 - .05 / tests)
    rows = []
    for cutoff, _, _ in COUNTS:
        for index, future in enumerate(futures):
            slot = 10 * cutoff + index
            draws = sample_endings(future, cutoff, prefixes, continuations,
                                   PREFIX_SEED + slot, TAIL_SEED + slot)
            rows.append({
                "cutoff": cutoff, "floor": cutoff / study.ROUNDS,
                "future": asdict(future), "prefix_seed": PREFIX_SEED + slot,
                "continuation_seed": TAIL_SEED + slot,
                **variance_explained(draws, critical),
            })
        group = [r for r in rows if r["cutoff"] == cutoff]
        best = max(r["variance_explained"] for r in group)
        upper = max(r["approximate_upper"] for r in group)
        print(f"{cutoff:2d} steps: best oracle forecast {best:.2%}, "
              f"largest approximate upper bound {upper:.2%}, floor {cutoff / study.ROUNDS:.2%}",
              flush=True)
    impact = []
    graphs = topology.networks()
    for label in topology.PRIMARY:
        prefix_seed = PREFIX_SEED + 200
        tail_seed = TAIL_SEED + 200
        draws = sample_endings(budget.PRIMARY[1], study.DUE, prefixes, continuations,
                               prefix_seed, tail_seed, layout=graphs[label])
        entry = variance_explained(draws, critical)
        impact.append({"network": label, "cutoff": study.DUE, "floor": study.DUE / study.ROUNDS,
                       "prefix_seed": prefix_seed, "continuation_seed": tail_seed, **entry})
        print(f"{label}: ideal at step {study.DUE} {entry['variance_explained']:.2%}, "
              f"approximate upper {entry['approximate_upper']:.2%}", flush=True)
    return {"prefixes_per_case": prefixes, "continuations_per_prefix": continuations,
            "topology_cases": impact, "familywise_tests": tests,
            "simultaneous_method": "one-sided Bonferroni normal-delta approximation",
            "critical_value": critical, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--prefixes", type=int, default=PREFIXES)
    parser.add_argument("--continuations", type=int, default=CONTINUATIONS)
    args = parser.parse_args()
    if args.prefixes < 2 or args.continuations < 2:
        parser.error("variance estimation requires at least two prefixes and continuations")
    results = experiment(args.prefixes, args.continuations)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "oracle-results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
