"""Matched early-history challenge and fixed-budget comparison for ELSEWHERE."""
import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np

import fatigue_study as fatigue
import study
import weather_study as weather


BLOCK_COUNTS = (4, 8, 16, 32)
T95 = (3.182446305, 2.364624251, 2.131449546, 2.039513446)
REFERENCE_PAIRS = 16384
TRIALS = 18
METHODS = ("Full runs", "Random selection", "Shop states", "Shop states and links")
BUDGET_DATA = "{{ELSEWHERE_BUDGET_DATA}}"


@dataclass(frozen=True)
class Future:
    family: str
    schedule: str
    layout: int
    name: str
    background: str = "lighter"
    rain: str = "clear"
    fatigue: str = "off"
    keep_aid: bool = False

    @property
    def case(self):
        return study.Case(self.family, self.schedule, weather.WORK_PER_ORDER, self.layout)


PRIMARY = (
    Future("ring", "single", 0, "Aid ends"),
    Future("ring", "single", 0, "Aid continues", keep_aid=True),
)


def held_out():
    for family, schedule, layout in (("ring", "staggered", 4), ("mesh", "single", 0)):
        yield Future(family, schedule, layout, "Standard late work", background="standard")
        yield Future(family, schedule, layout, "Aid ends")
        yield Future(family, schedule, layout, "Aid continues", keep_aid=True)
        yield Future(family, schedule, layout, "Late rain", rain="later")
        yield Future(family, schedule, layout, "Fatigue changes acceptance", fatigue="on")


def at_checkpoint(raw, future, seed):
    history = study.prefix_pair(raw, future.family)
    return fatigue.choose_prefixes(history, {"fatigue": future.fatigue}, seed)


def finish(raw, aid_input, prefix, future, adjacency, rows=None):
    without, with_aid = prefix
    if rows is not None:
        raw, aid_input = raw.take(rows), aid_input.take(rows)
        without, with_aid = without.take(rows), with_aid.take(rows)
    control = study.simulate_tail(raw, without, future.case, adjacency)
    treated = study.simulate_tail(aid_input, with_aid, future.case, adjacency)
    return (treated.sum(axis=2) - control.sum(axis=2)) / study.NODES


def late_inputs(raw, future):
    inputs = weather.disturbances(raw, {"weather": future.rain, "background": future.background})
    if not future.keep_aid:
        return inputs, inputs
    work = inputs.work.copy()
    work[:, study.DUE:, 0] -= study.AID
    return inputs, replace(inputs, work=work)


def get_reference(future, seed, predictors=None):
    raw = study.draws(seed, REFERENCE_PAIRS)
    prefix = at_checkpoint(raw, future, seed)
    without, with_aid = prefix
    early = (with_aid.overloaded.sum(axis=2) - without.overloaded.sum(axis=2)) / study.NODES
    inputs, treatment = late_inputs(raw, future)
    adjacency = study.graph(future.family, future.layout)
    tail = finish(inputs, treatment, prefix, future, adjacency)
    trace = study.interval(np.concatenate((early, tail), axis=1), 1.96).tolist()
    result = {"series": trace, "verdict": study.verdict(trace[-1])}
    y = tail[:, -1]
    if predictors is not None:
        variance = float(np.var(y, ddof=1))
        features = study.observations(raw, prefix, future.case, adjacency)
        result["early_variance_removed"] = [
            1 - float(np.var(y - np.clip(predictor(x), -1, 1), ddof=1)) / variance
            if variance > 0 else None
            for predictor, x in zip(predictors, features)
        ]
    return result, y


def challenge():
    futures = [get_reference(future, 105701) for future in PRIMARY]
    rows = [item[0] for item in futures]
    assert rows[0]["series"][:study.DUE] == rows[1]["series"][:study.DUE]
    delta = study.interval(futures[0][1] - futures[1][1], 1.96).tolist()
    raw = study.draws(105701, 48)
    prefixes = [at_checkpoint(raw, future, 105701) for future in PRIMARY]
    for first, second in zip(*prefixes):
        np.testing.assert_array_equal(first.overloaded, second.overloaded)
        np.testing.assert_array_equal(first.pending, second.pending)
        np.testing.assert_array_equal(first.last_load, second.last_load)
        np.testing.assert_array_equal(first.orders, second.orders)
    for variant in PRIMARY:
        for inputs in late_inputs(raw, variant):
            np.testing.assert_array_equal(inputs.work[:, :study.DUE], raw.work[:, :study.DUE])
    return {"end": rows[0], "continue": rows[1], "difference": delta, "checkpoint": study.DUE - 1}


def selected_block_averages(raw, treatment, prefixes, future, adjacency, blocks, prediction, priority, seed):
    rng = np.random.default_rng(seed)
    samples, weights = [], []
    for block in blocks:
        if priority is None:
            samples.append(rng.choice(block, study.FINISH_PAIRS, replace=False))
            weights.append(np.full(study.FINISH_PAIRS, 1 / study.FINISH_PAIRS))
        else:
            chosen, masses = study.sample_strata(block, priority, rng)
            samples.append(chosen)
            weights.append(masses)
    selected = np.concatenate(samples)
    completed = finish(raw, treatment, prefixes, future, adjacency, selected)[:, -1]
    residual = (completed - prediction[selected]).reshape(len(blocks), study.FINISH_PAIRS)
    return prediction[blocks].mean(axis=1) + np.sum(residual * weights, axis=1)


def budget_per_block():
    return 2 * study.NODES * (study.PREFIX_PAIRS * study.DUE +
                               study.FINISH_PAIRS * (study.ROUNDS - study.DUE))


def run_budgets(trial_count):
    predictors, risks = study.calibrate()
    blocks = np.arange(max(BLOCK_COUNTS) * study.PREFIX_PAIRS).reshape(-1, study.PREFIX_PAIRS)
    reference_rows, decisions = [], []
    for index, future in enumerate(held_out()):
        group = int(future.family == "mesh")
        ref, _ = get_reference(future, 105704 + group, predictors)
        reference_rows.append({
            "family": future.family, "schedule": future.schedule, "layout": future.layout,
            "name": future.name, "estimate": ref["series"][-1], "verdict": ref["verdict"],
            "early_variance_removed": ref["early_variance_removed"],
        })
        true_effect = ref["series"][-1][0]
        adjacency = study.graph(future.family, future.layout)
        for attempt in range(trial_count):
            seed = 106000 + group * 100 + attempt
            raw = study.draws(seed, blocks.size)
            prefixes = at_checkpoint(raw, future, seed)
            inputs, treatment = late_inputs(raw, future)
            features = study.observations(raw, prefixes, future.case, adjacency)
            base_predictions = [np.clip(model(x), -1, 1) for x, model in zip(features, predictors)]
            priorities = [np.exp(np.clip(model(x), -18, 0)) for x, model in zip(features, risks)]
            full = finish(inputs, treatment, prefixes, future, adjacency, blocks[:, :study.FULL_PAIRS].ravel())[:, -1]
            averages = [full.reshape(len(blocks), study.FULL_PAIRS).mean(axis=1)]
            for k, (variant, risk) in enumerate(((0, None), (0, priorities[0]), (1, priorities[1]))):
                averages.append(selected_block_averages(inputs, treatment, prefixes, future, adjacency, blocks,
                                                        base_predictions[variant], risk, seed * 7 + k))
            for block_count, critical in zip(BLOCK_COUNTS, T95):
                for method, values in zip(METHODS, averages):
                    estimate = study.interval(values[:block_count], critical)
                    decisions.append({
                        "case": index, "attempt": attempt, "method": method,
                        "blocks": block_count, "reference": true_effect,
                        "reference_verdict": ref["verdict"], "estimate": estimate.tolist(),
                        "verdict": study.verdict(estimate),
                    })

    budgets = [{
        "blocks": n, "updates": budget_per_block() * n,
        "table": study.summarize_decisions([row for row in decisions if row["blocks"] == n]),
    } for n in BLOCK_COUNTS]
    return reference_rows, budgets, decisions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=TRIALS)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if not 1 <= args.trials <= 100:
        parser.error("trials must be between 1 and 100")
    study.check_design()
    assert budget_per_block() == 2 * study.NODES * study.FULL_PAIRS * study.ROUNDS
    matched = challenge()
    reference, budgets, decisions = run_budgets(args.trials)
    uniform_threshold = 1 - ((1 / study.FULL_PAIRS - 1 / study.PREFIX_PAIRS) /
                             (1 / study.FINISH_PAIRS - 1 / study.PREFIX_PAIRS))
    result = {
        "uniformThreshold": uniform_threshold,
        "matched": matched, "reference": reference, "budgets": budgets, "decisions": decisions,
        "trials": args.trials, "referencePairs": REFERENCE_PAIRS, "margin": study.MARGIN,
        "developmentUpdates": 6 * (study.TRAIN_PAIRS + study.RISK_PAIRS) * study.ROUNDS * study.NODES * 2,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "budget-results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    template = Path(__file__).with_name("budget.template.html").read_text(encoding="utf8")
    assert template.count(BUDGET_DATA) == 1
    summary = {k: v for k, v in result.items() if k != "decisions"}
    (args.output / "ELSEWHERE-budget.html").write_text(
        template.replace(BUDGET_DATA, json.dumps(summary, separators=(",", ":"), allow_nan=False)), encoding="utf8")

    for row in (matched["end"], matched["continue"]):
        mean, low, high = row["series"][-1]
        print(f"Matched future: {row['verdict']} ({100 * mean:+.2f} pp, {100 * low:+.2f} to {100 * high:+.2f})")
    for entry in budgets:
        print("\n", entry["updates"], "shop updates per decision")
        for row in entry["table"]:
            print(f"{row['method']:24} {row['correct']} correct / {row['wrong']} wrong / {row['unclear']} unclear "
                  f"of {row['scored']}; interval covers {row['covers_reference']}/{row['total']}, error {100*row['mae']:.3f} pp")


if __name__ == "__main__":
    main()
