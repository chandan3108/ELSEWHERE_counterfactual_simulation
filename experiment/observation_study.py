"""Value of noiseless paid observations in a finite, declared family of late worlds."""
import argparse
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np

import placement_study as placement
import study
import topology_study as topology


PILOT_WORLDS = 8192
REFERENCE_WORLDS = 24576
TRIALS = 20
BUDGETS = (32, 128, 512)
PROBE_PRICES = (4, 16, 64)
PROBE_CAPS = (2, 5)
PILOT_SEED = 128101
OPENINGS = ("ring", "mesh")
PAIR_COUNT = placement.CROSS_LINKS // 2
SCENARIOS = tuple(product(range(1 << PAIR_COUNT), (False, True)))
QUESTIONS = tuple(range(PAIR_COUNT + 1))
FULL_STEPS = study.ROUNDS


def generate(family, seed, worlds, late_graphs):
    raw = study.draws(seed, worlds)
    prefixes = study.prefix_pair(raw, family)
    inputs = placement.with_partner_skew(topology.late_work(raw, topology.SLACK, topology.CONTRAST), .16)
    scenario = study.Case(family, "staggered", topology.ORDER_LOAD, 0)
    outputs = []
    for (mask, finite) in SCENARIOS:
        engine = placement.run_service_tail if finite else study.simulate_tail
        tails = tuple(engine(branch, prefix, scenario, late_graphs[mask])
                      for branch, prefix in zip(inputs, prefixes))
        outputs.append(placement.effect(tails))
    opening = study.graph(family, 0)
    features = study.observations(raw, prefixes, scenario, opening)[0]
    return np.array(outputs), features


def answers():
    # The graph questions reveal one specific edge, not local degree.
    return np.array([[int(not (mask & (1 << bit))) for bit in range(PAIR_COUNT)] +
                     [int(finite)] for mask, finite in SCENARIOS])


def split(support, question, table):
    return tuple(tuple(index for index in support if table[index, question] == answer)
                 for answer in (0, 1))


def shape(budget):
    finishes = (42 * budget) // 82
    starts = (FULL_STEPS * budget - (FULL_STEPS - study.DUE) * finishes) // study.DUE
    assert 2 <= finishes < starts and starts * study.DUE + finishes * (FULL_STEPS - study.DUE) <= FULL_STEPS * budget
    return starts, finishes


def uniform_intervals(outcome, prediction, choices, budget):
    starts, finishes = shape(budget)
    estimates = prediction[:, :starts].mean(axis=1)
    sample = np.take_along_axis(outcome[:, :starts], choices[:, :finishes], axis=1)
    residual = sample - np.take_along_axis(prediction[:, :starts], choices[:, :finishes], axis=1)
    estimates += residual.mean(axis=1)
    variance = sample.var(axis=1, ddof=1) / starts
    variance += (1 / finishes - 1 / starts) * residual.var(axis=1, ddof=1)
    half = 1.96 * np.sqrt(variance)
    return np.stack((estimates, estimates - half, estimates + half), axis=1)


def policy(pilot_intervals, table):
    @lru_cache(maxsize=None)
    def envelope(support):
        rows = pilot_intervals[np.array(support)]
        return rows[:, 0].mean(), rows[:, 1].min(), rows[:, 2].max()

    @lru_cache(maxsize=None)
    def choose(support, questions, depth):
        # Optimize count of unambiguous regimes. Prefer smaller remaining buckets on ties.
        if not support or study.verdict(envelope(support)) != "Unclear":
            return len(support), 0, None
        if depth == 0 or not questions:
            return 0, -len(support) ** 2, None
        best = 0, -len(support) ** 2, None
        for question in questions:
            next_questions = tuple(q for q in questions if q != question)
            branches = split(support, question, table)
            scores = [choose(branch, next_questions, depth - 1) for branch in branches if branch]
            gain = sum(score[0] for score in scores), sum(score[1] for score in scores)
            if gain > best[:2]:
                best = *gain, question
        return best

    return envelope, choose


def observe(index, allowed, queries, table, envelope, choose, random=None):
    remaining = tuple(range(len(SCENARIOS)))
    steps = 0
    while steps < queries and study.verdict(envelope(remaining)) == "Unclear":
        distinct = [q for q in allowed if 0 < table[np.array(remaining), q].sum() < len(remaining)]
        if random is None:
            _, _, question = choose(remaining, allowed, queries - steps)
        else:
            question = int(random.choice(distinct)) if distinct else None
        if question is None:
            break
        remaining = split(remaining, question, table)[table[index, question]]
        allowed = tuple(q for q in allowed if q != question)
        steps += 1
    assert index in remaining
    return envelope(remaining), steps


def tallies(truth, interval, weight=1):
    actual = study.verdict(truth)
    recorded = study.verdict(interval)
    return np.array([
        weight * (actual != "Unclear" and recorded == actual),
        weight * (actual != "Unclear" and recorded not in (actual, "Unclear")),
        weight * (actual != "Unclear" and recorded == "Unclear"),
        weight * (actual == "Unclear"),
        weight * (interval[1] <= truth[0] <= interval[2])
    ])


def named(counts):
    return dict(zip(("correct", "wrong", "unresolved", "unscored", "covers_reference"), map(int, counts)))


def exact_frontier(reference, table, envelope, choose):
    output = []
    for label, allowed in (("graph only", QUESTIONS[:-1]), ("graph and service", QUESTIONS)):
        for depth in range(len(allowed) + 1):
            counts = np.zeros(5, dtype=int)
            for index, truth in enumerate(reference):
                estimate, _ = observe(index, allowed, depth, table, envelope, choose)
                counts += tallies(truth, estimate)
            output.append({"questions": label, "budget_probes": depth, **named(counts)})
    return output


def score_trials(outputs, forecast, reference, table, envelope, choose, seed):
    random = np.random.default_rng(seed)
    permutation = {
        budget: np.stack([random.permutation(shape(budget)[0]) for _ in range(TRIALS)])
        for budget in BUDGETS
    }
    rows = []
    methods = ("full", "uniform", "random", "targeted")
    for cap, budget, price in product(PROBE_CAPS, BUDGETS, PROBE_PRICES):
        counts = {method: np.zeros(5, dtype=int) for method in methods}
        probe_count = min(cap, budget // price)
        used_queries = {"random": 0, "targeted": 0}
        for index, (outcome, truth) in enumerate(zip(outputs, reference)):
            series = np.stack([outcome[:, :budget].mean(axis=1)] * 3, axis=1)
            half = 1.96 * outcome[:, :budget].std(axis=1, ddof=1) / np.sqrt(budget)
            series[:, 1] -= half
            series[:, 2] += half
            for computed in series:
                counts["full"] += tallies(truth, computed)
            for computed in uniform_intervals(outcome, forecast, permutation[budget], budget):
                counts["uniform"] += tallies(truth, computed)

            for name in ("random", "targeted"):
                rng = random if name == "random" else None
                for attempt in range(TRIALS):
                    interval, used = observe(index, QUESTIONS, probe_count, table, envelope, choose, rng)
                    used_queries[name] += used
                    spare = budget - used * price
                    if study.verdict(interval) == "Unclear" and spare >= 2:
                        interval = study.interval(outcome[attempt, :spare], 1.96)
                    counts[name] += tallies(truth, interval)
        rows.append({"cap": cap, "budget": budget, "probe_price": price, "used_queries": used_queries,
                     "methods": {key: named(value) for key, value in counts.items()}})
    return rows


def experiment():
    outward = placement.outward_graph()
    graphs = [placement.partner_layout(outward, mask) for mask in range(1 << PAIR_COUNT)]
    pilot, features = generate("ring", PILOT_SEED, PILOT_WORLDS, graphs)
    classifier = study.fit(features, pilot.mean(axis=0))
    multiplier = NormalDist().inv_cdf(1 - .05 / (2 * len(SCENARIOS)))
    pilot_intervals = study.interval(pilot.T, multiplier)
    table = answers()
    envelope, choose = policy(pilot_intervals, table)
    results = []
    largest_starts = shape(max(BUDGETS))[0]
    for i, opening in enumerate(OPENINGS):
        reference_worlds, _ = generate(opening, 128201 + i, REFERENCE_WORLDS, graphs)
        reference = study.interval(reference_worlds.T, multiplier)
        trial_worlds, observed = generate(opening, 128301 + i, TRIALS * largest_starts, graphs)
        features = np.clip(classifier(observed), -1, 1).reshape(TRIALS, largest_starts)
        rows = score_trials(trial_worlds.reshape(len(SCENARIOS), TRIALS, largest_starts),
                            features, reference, table, envelope, choose, 128401 + i)
        results.append({"opening": opening, "reference": reference.tolist(),
                        "graph_information": exact_frontier(reference, table, envelope, choose),
                        "budgets": rows})
    return {"pilot_opening": "ring", "pilot_seed": PILOT_SEED,
            "pilot_worlds_per_scenario": PILOT_WORLDS, "reference_worlds_per_scenario": REFERENCE_WORLDS,
            "scenarios": [{"swapped_pairs_mask": mask, "finite_service": finite} for mask, finite in SCENARIOS],
            "scenario_probability": 1 / len(SCENARIOS), "questions": table.tolist(),
            "pilot_intervals": pilot_intervals.tolist(), "max_probes": PROBE_CAPS, "trial_seeds_per_opening": TRIALS,
            "whole_run_units": "one unit is the updates required to complete a paired trajectory",
            "pilot_pair_step_updates": PILOT_WORLDS * (study.DUE + len(SCENARIOS) * (FULL_STEPS - study.DUE)),
            "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    result = experiment()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "observation-results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    for case in result["results"]:
        print(case["opening"], "opening")
        for item in case["graph_information"]:
            print(item)
        for row in case["budgets"]:
            if row["probe_price"] == 16 and row["budget"] >= 128:
                print(row)


if __name__ == "__main__":
    main()
