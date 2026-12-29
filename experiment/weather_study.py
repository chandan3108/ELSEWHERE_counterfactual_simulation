"""Matched weather stress test for ELSEWHERE. Run with Python and NumPy."""
import argparse
from dataclasses import replace
from pathlib import Path
import json

import numpy as np

import study


WORK_PER_ORDER = .175
LATE_WORK_REDUCTION = .14
RAIN_LOAD = .12
RAIN_LENGTH = 2
WEATHER = {"clear": None, "deadline": study.DUE, "later": study.DUE + 2}
BACKGROUNDS = ("standard", "lighter")
CONDITIONS = (("ring", "single"), ("ring", "staggered"), ("mesh", "single"))


def disturbances(inputs, setting):
    """Apply the same extra work to both policy branches after the lock."""
    work = inputs.work.copy()
    if setting["background"] == "lighter":
        work[:, study.DUE:] -= LATE_WORK_REDUCTION
    start = WEATHER[setting["weather"]]
    if start is not None:
        work[:, start:start + RAIN_LENGTH, study.GROUP:] += RAIN_LOAD
    return replace(inputs, work=work)


def tail_measurements(inputs, prefixes, case):
    adjacency = study.graph(case.family, case.layout)
    flags = tuple(study.simulate_tail(inputs, prefix, case, adjacency) for prefix in prefixes)
    shares = tuple(flag.mean(axis=2) for flag in flags)
    return shares[1] - shares[0], np.array(shares)


def summarize_weather(family, schedule):
    """Cross rain timing and background with both layouts on one shared draw."""
    inputs = study.draws(97000 + int(family == "mesh"), study.REFERENCE_PAIRS)
    prefixes = study.prefix_pair(inputs, family)
    base, aid = prefixes
    early = (aid.overloaded.sum(axis=2) - base.overloaded.sum(axis=2)) / study.NODES
    results = []
    standard_effect = {}
    for background in BACKGROUNDS:
        for name in WEATHER:
            setting = {"family": family, "schedule": schedule, "load": WORK_PER_ORDER,
                       "background": background, "weather": name,
                       "seed_group": CONDITIONS.index((family, schedule))}
            shifted = disturbances(inputs, setting)
            assert np.array_equal(inputs.work[:, :study.DUE], shifted.work[:, :study.DUE])
            data = [
                tail_measurements(shifted, prefixes, study.Case(family, schedule, WORK_PER_ORDER, layout))
                for layout in (0, 4)
            ]
            effects = np.stack([effects for effects, _ in data])
            branches = np.stack([shares for _, shares in data])
            if name == "clear":
                clear = effects
            if background == "standard":
                standard_effect[name] = effects
            change = effects - clear
            change_with_slack = effects - standard_effect[name]
            series = [study.interval(np.concatenate((early, row), axis=1), 1.96).tolist() for row in effects]
            results.append({
                **setting,
                "series": series,
                "verdicts": [study.verdict(history[-1]) for history in series],
                "contrast": study.interval(effects[0, :, -1] - effects[1, :, -1], 1.96).tolist(),
                "rather_than_clear": [
                    {"final": study.interval(row[:, -1], 1.96).tolist(),
                     "late_average": study.interval(row.mean(axis=1), 1.96).tolist()}
                    for row in change
                ],
                "changes_by_layout": study.interval(change[0, :, -1] - change[1, :, -1], 1.96).tolist(),
                "lighter_rather_than_standard": [study.interval(row[:, -1], 1.96).tolist() for row in change_with_slack],
                "overload": branches[:, :, :, -1].mean(axis=2).tolist(),
                "saturation": (branches[:, :, :, -1] == 1).mean(axis=2).tolist(),
            })
    return results


def validate_disturbance():
    inputs = study.draws(1, 64)
    untouched = inputs.work.copy()
    for background in BACKGROUNDS:
        for name, start in WEATHER.items():
            setting = {"background": background, "weather": name}
            changed = disturbances(inputs, setting)
            delta = np.zeros((study.ROUNDS, study.NODES))
            if background == "lighter":
                delta[study.DUE:] -= LATE_WORK_REDUCTION
            if start is not None:
                delta[start:start + RAIN_LENGTH, study.GROUP:] += RAIN_LOAD
            np.testing.assert_allclose(changed.work, inputs.work + delta, rtol=0, atol=1e-15)
            np.testing.assert_array_equal(changed.work[:, :study.DUE], inputs.work[:, :study.DUE])
            assert changed.order is inputs.order and changed.partner is inputs.partner
            for original, copy in zip(study.prefix_pair(inputs, "ring"), study.prefix_pair(changed, "ring")):
                np.testing.assert_array_equal(original.overloaded, copy.overloaded)
                np.testing.assert_array_equal(original.orders, copy.orders)
                np.testing.assert_array_equal(original.pending, copy.pending)
    np.testing.assert_array_equal(inputs.work, untouched)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=study.TRIALS)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if not 1 <= args.trials <= 100:
        parser.error("trials must be between 1 and 100")
    study.check_design()
    validate_disturbance()
    cases = [case for family, schedule in CONDITIONS for case in summarize_weather(family, schedule)]
    holdouts = [case for case in cases if (case["family"], case["schedule"]) != CONDITIONS[0]]
    selection = study.benchmark(holdouts, args.trials, prepare_inputs=disturbances, seed_base=98000)
    selection["by_weather"] = {
        name: study.summarize_decisions([row for row in selection["rows"] if row["weather"] == name])
        for name in WEATHER
    }
    result = {
        "cases": cases, "selection": selection, "margin": study.MARGIN, "referencePairs": study.REFERENCE_PAIRS,
        "constants": {"shops": study.NODES, "group": study.GROUP, "rounds": study.ROUNDS,
                      "due": study.DUE, "ordersClose": study.ORDERS_CLOSE,
                      "aid": study.AID, "spillover": study.SPILLOVER, "loadOptions": (WORK_PER_ORDER,)},
        "graphs": {family: [np.argwhere(np.triu(study.graph(family, change), k=1)).tolist() for change in (0, 4)]
                   for family in ("ring", "mesh")},
        "weatherTest": {"levels": WEATHER, "rainLoad": RAIN_LOAD, "rainLength": RAIN_LENGTH,
                        "lighterLoad": LATE_WORK_REDUCTION, "workPerOrder": WORK_PER_ORDER},
        "replays": study.replay_data(),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    public = {key: value for key, value in result.items() if key != "replays"}
    (args.output / "weather-results.json").write_text(
        json.dumps(public, indent=2, allow_nan=False) + "\n", encoding="utf8")
    embedded = {**result, "selection": {key: value for key, value in selection.items() if key != "rows"}}
    template = Path(__file__).with_name("demo.template.html").read_text(encoding="utf8")
    assert template.count(study.DATA_MARKER) == 1
    (args.output / "ELSEWHERE-weather.html").write_text(
        template.replace(study.DATA_MARKER, json.dumps(embedded, separators=(",", ":"), allow_nan=False)),
        encoding="utf8")

    for case in cases:
        mean = [100 * timeline[-1][0] for timeline in case["series"]]
        paired = [100 * change["final"][0] for change in case["rather_than_clear"]]
        saturation = [100 * row[0] for row in case["saturation"]]
        print(f"{case['family']:4} {case['schedule']:9} {case['background']:8} {case['weather']:8} "
              f"final {mean[0]:+.3f}/{mean[1]:+.3f} pp; rain Δ {paired[0]:+.3f}/{paired[1]:+.3f} pp; "
              f"all-overloaded without aid {saturation[0]:.1f}%/{saturation[1]:.1f}%")
    print(f"\n{selection['budget']:,} shop updates per decision.")
    for row in selection["table"]:
        print(f"{row['method']:27} error {100*row['mae']:.3f} pp, coverage {row['covers_reference']}/{row['total']}; "
              f"{row['correct']} correct / {row['wrong']} wrong / {row['unclear']} unclear of {row['scored']} scored.")


if __name__ == "__main__":
    main()
