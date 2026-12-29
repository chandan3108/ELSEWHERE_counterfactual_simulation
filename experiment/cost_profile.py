"""Diagnostic timings for the existing equal-update simulation benchmark."""
import argparse
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

import budget_study as budget
import study


BLOCKS = 8
REPEATS = 15
METHODS = ("full", "uniform", "states", "links")
BREAKDOWN = ("opening", "features", "completion_and_interval")


def timed_estimate(future, raw, blocks, graph, fits, policy, seed):
    forecasts, risks = fits
    start = perf_counter()
    if policy == "full":
        draw = raw.take(blocks[:, :study.FULL_PAIRS].ravel())
        opening = budget.at_checkpoint(draw, future, seed)
        before_features = perf_counter()
        prepared, aided = budget.late_inputs(draw, future)
        before_tail = perf_counter()
        outcomes = budget.finish(prepared, aided, opening, future, graph)[:, -1]
        block_value = outcomes.reshape(len(blocks), study.FULL_PAIRS).mean(axis=1)
    else:
        opening = budget.at_checkpoint(raw, future, seed)
        before_features = perf_counter()
        prepared, aided = budget.late_inputs(raw, future)
        features = study.observations(raw, opening, future.case, graph)
        variant = int(policy == "links")
        expected = np.clip(forecasts[variant](features[variant]), -1, 1)
        risk = (np.exp(np.clip(risks[variant](features[variant]), -18, 0))
                if policy != "uniform" else None)
        before_tail = perf_counter()
        block_value = budget.selected_block_averages(prepared, aided, opening, future, graph, blocks,
                                                     expected, risk, seed * 7 + METHODS.index(policy))
    interval = study.interval(block_value, study.T95)
    stop = perf_counter()
    return {"wall_ms": 1000 * (stop - start),
            "stages_ms": {name: 1000 * seconds for name, seconds in zip(
                BREAKDOWN, (before_features - start, before_tail - before_features, stop - before_tail)
            )}, "estimate": interval.tolist()}


def pilot_profile():
    timings = []
    fits = study.calibrate()
    for _ in range(7):
        t0 = perf_counter()
        fits = study.calibrate()
        timings.append(1000 * (perf_counter() - t0))
    return fits, timings


def experiment():
    fits, pilot = pilot_profile()
    blocks = np.arange(BLOCKS * study.PREFIX_PAIRS).reshape(BLOCKS, study.PREFIX_PAIRS)
    modes = tuple(budget.held_out())
    cases = (modes[1], modes[-2])
    results = []
    for index, future in enumerate(cases):
        graph = study.graph(future.family, future.layout)
        bucket = {name: [] for name in METHODS}
        for trial in range(REPEATS + 1):
            seed = 129401 + 100 * index + trial
            raw = study.draws(seed, blocks.size)
            for method in np.random.default_rng(seed).permutation(METHODS):
                timed = timed_estimate(future, raw, blocks, graph, fits, method, seed)
                if trial:
                    bucket[method].append(timed)
        results.append({"network": future.family, "condition": future.name,
                        "policies": {name: {"median_ms": float(np.median([run["wall_ms"] for run in runs])),
                                            "iqr_ms": np.quantile([run["wall_ms"] for run in runs],
                                                                  [.25, .75]).tolist(),
                                            "trials": runs}
                                     for name, runs in bucket.items()}})
    return {"clock": "perf_counter, prepared common random draws outside the timed region",
            "system": platform.system(), "machine": platform.machine(),
            "python": platform.python_version(), "numpy": np.__version__, "repetitions": REPEATS,
            "shop_updates_per_decision": BLOCKS * budget.budget_per_block(),
            "pilot_ms": pilot, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    profile = experiment()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "cost-results.json").write_text(json.dumps(profile, indent=2, allow_nan=False) + "\n",
                                                    encoding="utf8")
    print("pilot ms", round(float(np.median(profile["pilot_ms"])), 1))
    for case in profile["results"]:
        print(case["network"], case["condition"],
              {name: round(row["median_ms"], 3) for name, row in case["policies"].items()})


if __name__ == "__main__":
    main()
