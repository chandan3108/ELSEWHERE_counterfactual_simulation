"""Matched test of a fatigue-based order rule in the ELSEWHERE shop network."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

import study
import weather_study as weather


FATIGUE_GROWTH = .25
FATIGUE_RECOVERY = .125
MAX_REFUSAL = .65
REFUSAL_SEED_OFFSET = 100000000
MODES = ("off", "on")


def refusal_draws(seed, size):
    rng = np.random.default_rng(seed + REFUSAL_SEED_OFFSET)
    return rng.random((size, study.ORDERS_CLOSE, study.NODES))


def apply_fatigue(prefix, draws):
    """Filter feasible orders using the receiver's past overload."""
    fatigue = np.zeros((len(prefix.orders), study.NODES))
    kept = prefix.orders.copy()
    pending = np.zeros_like(prefix.pending)
    for step in range(study.ORDERS_CLOSE):
        proposed = prefix.orders[:, step]
        receiver_fatigue = np.take_along_axis(fatigue, np.maximum(proposed, 0), axis=1)
        declined = (proposed >= 0) & (draws[:, step] < MAX_REFUSAL * receiver_fatigue)
        accepted = kept[:, step]
        accepted[declined] = -1
        world, shop = np.nonzero(accepted >= 0)
        np.add.at(pending[:, int(step >= 3)], (world, accepted[world, shop]), 1)
        fatigue = np.clip(fatigue + np.where(prefix.overloaded[:, step], FATIGUE_GROWTH, -FATIGUE_RECOVERY), 0, 1)
    return replace(prefix, pending=pending, orders=kept)


def choose_prefixes(prefixes, setting, seed):
    if setting["fatigue"] == "off":
        return prefixes
    coins = refusal_draws(seed, len(prefixes[0].orders))
    return tuple(apply_fatigue(prefix, coins) for prefix in prefixes)


def summarize_configuration(family, schedule):
    seed = 99100 + int(family == "mesh")
    data = study.draws(seed, study.REFERENCE_PAIRS)
    ordinary = study.prefix_pair(data, family)
    modified = choose_prefixes(ordinary, {"fatigue": "on"}, seed)
    base, aided = ordinary
    early = (aided.overloaded.sum(axis=2) - base.overloaded.sum(axis=2)) / study.NODES
    order_totals = np.stack([np.count_nonzero(p.orders >= 0, axis=(1, 2)) for p in ordinary])
    cases = []
    for background in weather.BACKGROUNDS:
        for mode, prefixes in zip(MODES, (ordinary, modified)):
            setting = {
                "family": family, "schedule": schedule, "load": weather.WORK_PER_ORDER,
                "background": background, "fatigue": mode, "weather": "clear",
                "seed_group": weather.CONDITIONS.index((family, schedule)),
            }
            inputs = weather.disturbances(data, setting)
            measured = [weather.tail_measurements(inputs, prefixes,
                        study.Case(family, schedule, weather.WORK_PER_ORDER, layout)) for layout in (0, 4)]
            effects = np.stack([effect for effect, _ in measured])
            shares = np.stack([outcomes for _, outcomes in measured])
            if mode == "off":
                no_fatigue = effects
            traces = [study.interval(np.concatenate((early, row), axis=1), 1.96).tolist() for row in effects]
            delta = effects - no_fatigue
            counts = np.stack([np.count_nonzero(p.orders >= 0, axis=(1, 2)) for p in prefixes])
            cases.append({
                **setting, "series": traces,
                "verdicts": [study.verdict(row[-1]) for row in traces],
                "contrast": study.interval(effects[0, :, -1] - effects[1, :, -1], 1.96).tolist(),
                "fatigue_delta": [study.interval(row[:, -1], 1.96).tolist() for row in delta],
                "overload": shares[:, :, :, -1].mean(axis=2).tolist(),
                "accepted": counts.mean(axis=1).tolist(),
                "declined": (order_totals - counts).mean(axis=1).tolist(),
            })
    return cases


def validate_fatigue():
    for family, _ in weather.CONDITIONS:
        seed = 2777
        inputs = study.draws(seed, 64)
        raw = study.prefix_pair(inputs, family)
        modified = choose_prefixes(raw, {"fatigue": "on"}, seed)
        for off, on in zip(raw, modified):
            np.testing.assert_array_equal(on.overloaded, off.overloaded)
            np.testing.assert_array_equal(on.last_load, off.last_load)
            assert np.all((on.orders == off.orders) | (on.orders == -1))
            assert on.pending.sum() == np.count_nonzero(on.orders >= 0)
            assert np.any(off.pending > on.pending)

    # Receiver 01 is overloaded twice, recovers at step 2 and rejects at step 2.
    shape = (1, study.DUE, study.NODES)
    overload = np.zeros(shape, dtype=bool)
    overload[0, :2, 0] = True
    orders = np.full((1, study.ORDERS_CLOSE, study.NODES), -1, dtype=int)
    orders[0, 2, 1] = 0
    pending = np.zeros((1, 2, study.NODES), dtype=int)
    pending[0, 0, 0] = 1
    prefix = study.Prefix(overload, pending, np.zeros((1, study.NODES)), orders)
    coins = np.full_like(orders, .3, dtype=float)
    assert not prefix.overloaded[0, 2, 0] and apply_fatigue(prefix, coins).orders[0, 2, 1] == -1
    assert apply_fatigue(prefix, np.full_like(coins, .4)).orders[0, 2, 1] == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=study.TRIALS)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if not 1 <= args.trials <= 100:
        parser.error("trials must be between 1 and 100")
    study.check_design()
    validate_fatigue()
    cases = [case for family, schedule in weather.CONDITIONS for case in summarize_configuration(family, schedule)]
    test = [case for case in cases if (case["family"], case["schedule"]) != weather.CONDITIONS[0]]
    selection = study.benchmark(test, args.trials, seed_base=100200,
                                prepare_inputs=weather.disturbances, prepare_prefixes=choose_prefixes)
    selection["by_fatigue"] = {
        mode: study.summarize_decisions([row for row in selection["rows"] if row["fatigue"] == mode])
        for mode in MODES
    }
    result = {
        "cases": cases, "selection": selection, "margin": study.MARGIN, "referencePairs": study.REFERENCE_PAIRS,
        "constants": {"shops": study.NODES, "group": study.GROUP, "rounds": study.ROUNDS,
                      "due": study.DUE, "ordersClose": study.ORDERS_CLOSE,
                      "aid": study.AID, "spillover": study.SPILLOVER, "loadOptions": (weather.WORK_PER_ORDER,)},
        "graphs": {family: [np.argwhere(np.triu(study.graph(family, change), k=1)).tolist() for change in (0, 4)]
                   for family in ("ring", "mesh")},
        "fatigueTest": {"growth": FATIGUE_GROWTH, "recovery": FATIGUE_RECOVERY, "maxRefusal": MAX_REFUSAL,
                        "lighterLoad": weather.LATE_WORK_REDUCTION, "workPerOrder": weather.WORK_PER_ORDER,
                        "demoReplay": 4},
        "replays": [
            {**sample, "refusal": refusal_draws(sample["seed"], 1)[0].tolist()}
            for sample in study.replay_data()
        ],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    public = {key: value for key, value in result.items() if key != "replays"}
    (args.output / "fatigue-results.json").write_text(
        json.dumps(public, indent=2, allow_nan=False) + "\n", encoding="utf8")
    embedded = {**result, "selection": {key: value for key, value in selection.items() if key != "rows"}}
    template = Path(__file__).with_name("demo.template.html").read_text(encoding="utf8")
    assert template.count(study.DATA_MARKER) == 1
    (args.output / "ELSEWHERE-fatigue.html").write_text(
        template.replace(study.DATA_MARKER, json.dumps(embedded, separators=(",", ":"), allow_nan=False)),
        encoding="utf8")
    for case in cases:
        mean = [100 * history[-1][0] for history in case["series"]]
        queue = case["accepted"]
        print(f"{case['family']:4} {case['schedule']:9} {case['background']:8} {case['fatigue']:3} "
              f"final {mean[0]:+.3f}/{mean[1]:+.3f} pp; accepted no aid / aid {queue[0]:.2f}/{queue[1]:.2f}")
    print(f"\n{selection['budget']:,} shop updates per decision.")
    for row in selection["table"]:
        print(f"{row['method']:27} error {100*row['mae']:.3f} pp; coverage {row['covers_reference']}/{row['total']}; "
              f"{row['correct']} correct / {row['wrong']} wrong / {row['unclear']} unclear of {row['scored']} scored.")


if __name__ == "__main__":
    main()
