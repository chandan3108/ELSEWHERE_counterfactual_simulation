"""Vary the observation checkpoint at a fixed simulation cost."""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

import budget_study as budget
import study


# N early starts and M finishes use the same updates as K full pairs.
COUNTS = ((4, 147, 56), (6, 126, 49), (8, 112, 42), (10, 100, 37), (12, 90, 34))
K = study.FULL_PAIRS
TRAIN_WORLDS = 1024
TEST_WORLDS = 16384
BEGIN_TRAIN = 122100
BEGIN_TEST = 122200
TRAIN = tuple(
    budget.Future("ring", "single", layout, name, background=background, keep_aid=keep)
    for layout in (0, 2) for name, background, keep in (
        ("Standard late work", "standard", False), ("Aid ends", "lighter", False), ("Aid continues", "lighter", True)
    )
)


@dataclass(frozen=True)
class Recorded:
    future: budget.Future
    histories: tuple
    orders: tuple
    inputs: tuple
    outcome: np.ndarray


def record(future, seed, worlds):
    raw = study.draws(seed, worlds)
    prefixes = budget.at_checkpoint(raw, future, seed)
    inputs = budget.late_inputs(raw, future)
    adjacency = study.graph(future.family, future.layout)
    histories = tuple(
        np.concatenate((prefix.overloaded, study.simulate_tail(branch, prefix, future.case, adjacency)), axis=1)
        for prefix, branch in zip(prefixes, inputs)
    )
    no_aid, aid = histories
    outcome = (aid[:, -1].sum(axis=1) - no_aid[:, -1].sum(axis=1)) / study.NODES
    return Recorded(future, histories, tuple(prefix.orders for prefix in prefixes), inputs, outcome)


def queue_for(orders, start, end):
    window = orders[:, start:end]
    world, step, shop = np.nonzero(window >= 0)
    queue = np.zeros((len(orders), study.NODES), dtype=int)
    np.add.at(queue, (world, window[world, step, shop]), 1)
    return queue


def observed(recording, cutoff):
    """Features available after exactly cutoff simulation steps."""
    t = cutoff - 1
    future = recording.future
    adjacency = study.graph(future.family, future.layout if t >= study.DUE else 0)
    weights = study.network_weights(adjacency)
    basic, graph = [], []
    for branch, (path, orders, observed_inputs) in enumerate(zip(recording.histories, recording.orders, recording.inputs)):
        queued = queue_for(orders, 0, min(cutoff, study.ORDERS_CLOSE))
        due = queued if t >= study.DUE else 0
        if study.DUE <= t < study.DUE + 2 and future.schedule == "staggered":
            due = queue_for(orders, 0, 3)
        previous = path[:, t - 1]
        spill = study.SPILLOVER * np.einsum("bi,ij->bj", previous, weights)
        load = observed_inputs.work[:, t] + spill + future.case.load * due
        if branch == 1 and t < study.DUE:
            load[:, 0] -= study.AID
        capacity = observed_inputs.capacity
        np.testing.assert_array_equal(load > capacity, path[:, t])

        worker = branch == 1 and (t < study.DUE or future.keep_aid)
        basic += [
            capacity, capacity - load, path[:, t], path[:, :cutoff].mean(axis=1),
            queued, np.full((len(load), 1), int(worker)),
        ]
        graph += [
            np.einsum("bi,ij->bj", queued, weights),
            np.einsum("bi,ij->bj", path[:, t], weights),
            np.einsum("bi,ij->bj", capacity - load, weights),
        ]
    state = np.concatenate(basic, axis=1)
    return state, np.concatenate([state, *graph], axis=1)


def order_ablation():
    """Replay the aid-withdrawal reference with zero work per accepted order."""
    future = budget.PRIMARY[0]
    seed = 105701  # Same draw as the matched-history challenge.
    raw = study.draws(seed, budget.REFERENCE_PAIRS)
    prefixes = budget.at_checkpoint(raw, future, seed)
    control_inputs, _ = budget.late_inputs(raw, future)
    no_order_cost = study.Case(future.family, future.schedule, 0.0, future.layout)
    adjacency = study.graph(future.family, future.layout)
    tail = study.paired_tail(control_inputs, prefixes, no_order_cost, adjacency)
    assert np.all(tail <= 0)
    return {
        "pairs": budget.REFERENCE_PAIRS,
        "seed": seed,
        "mean_accepted_orders": [float(x.pending.sum(axis=(1, 2)).mean()) for x in prefixes],
        "closing_effect": study.interval(tail[:, -1], 1.96).tolist(),
    }


def check_design():
    for cutoff, n, m in COUNTS:
        assert 0 < m < K < n and cutoff < study.ROUNDS
        assert cutoff * n + (study.ROUNDS - cutoff) * m == study.ROUNDS * K
    keep, end = [record(future, 122190, 96) for future in budget.PRIMARY]
    for cutoff, _, _ in COUNTS:
        if cutoff <= study.DUE:
            for x, twin in zip(observed(keep, cutoff), observed(end, cutoff)):
                np.testing.assert_array_equal(x, twin)


def experiment():
    check_design()
    development = [record(future, BEGIN_TRAIN + i, TRAIN_WORLDS) for i, future in enumerate(TRAIN)]
    # Use common events across late regimes inside each held-out topology.
    test = [record(future, BEGIN_TEST + int(future.family == "mesh"), TEST_WORLDS)
            for future in budget.held_out()]
    y_train = np.concatenate([row.outcome for row in development])
    rows = []
    for cutoff, n, m in COUNTS:
        features = [observed(row, cutoff) for row in development]
        predictors = [study.fit(np.concatenate([x[j] for x in features]), y_train) for j in range(2)]
        threshold = cutoff * n / (study.ROUNDS * K)
        for row in test:
            y = row.outcome
            variance = float(np.var(y, ddof=1))
            measures = []
            for x, predictor in zip(observed(row, cutoff), predictors):
                prediction = np.clip(predictor(x), -1, 1)
                residual_variance = float(np.var(y - prediction, ddof=1))
                removed = 1 - residual_variance / variance
                ratio = K / n + K * (1 / m - 1 / n) * residual_variance / variance
                assert (removed > threshold) == (ratio < 1)
                measures.append({"variance_removed": removed, "variance_ratio": ratio})
            rows.append({"cutoff": cutoff, "starts": n, "finishes": m, "threshold": threshold,
                         "future": asdict(row.future), "state": measures[0], "links": measures[1]})
    return {"rows": rows, "train_worlds_per_case": TRAIN_WORLDS, "test_worlds_per_case": TEST_WORLDS,
            "full_pairs": K, "horizon": study.ROUNDS, "training": [asdict(r) for r in TRAIN],
            "training_seed_start": BEGIN_TRAIN, "test_seed_start": BEGIN_TEST}


def plot_checkpoint(plt, data, path):
    times = np.array([plan[0] for plan in COUNTS])
    groups = [[row for row in data["rows"] if row["cutoff"] == time] for time in times]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.1, 3.65), constrained_layout=True)

    for key, title, color, marker in (
        ("state", "Shop states", "#34667e", "o"),
        ("links", "States + links", "#73517e", "s"),
    ):
        best = [max(row[key]["variance_removed"] for row in rows) for rows in groups]
        left.plot(times, 100 * np.array(best), marker=marker, color=color, label=title, lw=1.7, ms=4)
        for time, rows in zip(times, groups):
            offset = -.10 if key == "state" else .10
            ratios = [row[key]["variance_ratio"] for row in rows]
            right.scatter(np.full(len(ratios), time + offset), ratios, s=15, color=color,
                          marker=marker, alpha=.45, linewidths=0)

    left.plot(times, [100 * rows[0]["threshold"] for rows in groups], "--", color="#9c4a32",
              label="Tested split", lw=1.7)
    left.plot(times, 100 * times / data["horizon"], ":", color="#9c4a32",
              label="Floor for any split", lw=1.7)
    right.axhline(1, color="#9c4a32", linestyle="--", lw=1.7, label="Full runs")
    left.set_title("A   Forecast vs. break-even", loc="left", fontweight="bold")
    right.set_title("B   Precision at equal cost", loc="left", fontweight="bold")
    left.set_ylabel("Outcome variance removed (%)")
    left.set_ylim(0, 104)
    right.set_ylabel("Variance relative to full runs")
    right.set_yscale("log")
    right.set_ylim(.9, 7.3)
    right.set_yticks((1, 1.5, 2, 3, 4, 6), labels=("1×", "1.5×", "2×", "3×", "4×", "6×"))
    right.yaxis.set_minor_locator(plt.NullLocator())
    for ax in (left, right):
        ax.set_xticks(times)
        ax.set_xlabel("Steps completed at checkpoint")
        ax.grid(axis="y", color="#e4eae6", linewidth=.7)
        ax.set_axisbelow(True)
    left.legend(loc="upper left", frameon=False, fontsize=8.5)
    right.legend(loc="lower right", frameon=False, fontsize=8.5)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_matched(plt, matched, path):
    fig, ax = plt.subplots(figsize=(9.1, 3.6), constrained_layout=True)
    x = np.arange(1, study.ROUNDS + 1)
    split = study.DUE - 1
    end = 100 * np.array(matched["end"]["series"])
    keep = 100 * np.array(matched["continue"]["series"])

    ax.axhline(0, color="#a9b6ad", lw=1)
    ax.axvspan(study.DUE, study.ROUNDS + 2.15, color="#edf2ee")
    ax.grid(axis="y", color="#e4eae6", linewidth=.7)
    ax.set_axisbelow(True)
    ax.plot(x[:split + 1], end[:split + 1, 0], color="#263f46", lw=2.2)
    ax.fill_between(x[:split + 1], end[:split + 1, 1], end[:split + 1, 2],
                    color="#263f46", alpha=.17, linewidth=0)
    for values, color, style, label in (
        (end, "#9c4a32", "-", "Worker leaves"),
        (keep, "#287064", "--", "Worker stays"),
    ):
        ax.plot(x[split:], values[split:, 0], color=color, linestyle=style, lw=2.2)
        ax.fill_between(x[split:], values[split:, 1], values[split:, 2],
                        color=color, alpha=.24, linewidth=0)
        ax.plot(x[-1], values[-1, 0], "o", color=color, ms=4)
        ax.text(x[-1] + .20, values[-1, 0], label, va="center", color=color, weight="bold", fontsize=9.5)

    ax.text(study.DUE - .2, 6.9, "Same first 8 steps", color="#263f46", ha="right", fontsize=9)
    ax.text(study.DUE + .2, 6.9, "Orders come due", color="#263f46", fontsize=9)
    ax.set_ylim(-15.5, 8.3)
    ax.set_xlim(1, study.ROUNDS + 2.1)
    ax.set_xticks((1, 3, 5, 8, 10, 12, 14))
    ax.set_xlabel("Simulation step")
    ax.set_ylabel("Change in share of overloaded shops\\n(percentage points)")
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    result = experiment()
    assert len(result["rows"]) == 50
    result["order_ablation"] = order_ablation()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "checkpoint-results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#a9b6ad", "figure.facecolor": "white",
        "text.color": "#263530", "axes.labelcolor": "#263530",
    })
    figures = args.output / "paper" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plot_checkpoint(plt, result, figures / "checkpoint-frontier.png")
    plot_matched(plt, budget.challenge(), figures / "matched-futures.png")
    for cutoff, n, m in COUNTS:
        group = [r for r in result["rows"] if r["cutoff"] == cutoff]
        threshold = group[0]["threshold"]
        best = max(r[k]["variance_removed"] for k in ("state","links") for r in group)
        median = [np.median([r[k]["variance_removed"] for r in group]) for k in ("state","links")]
        winners = sum(r[k]["variance_ratio"] < 1 for r in group for k in ("state","links"))
        print(cutoff, f"{n}/{m} starts/finishes", f"break-even {threshold:.2%}", f"best {best:.2%}",
              f"median {median[0]:.2%}/{median[1]:.2%}", f"{winners} of 20 below full-run variance")


if __name__ == "__main__":
    main()
