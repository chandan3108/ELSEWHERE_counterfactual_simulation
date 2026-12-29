"""Hold aid fixed and vary the network that transmits pressure after the deadline."""
import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path

import numpy as np

import study


REFERENCE_PAIRS = 32768
SCREEN_PAIRS = 4096
SCREEN_SEED = 122300
REFERENCE_SEED = 123100
SENSITIVITY_SEED = 123300
SLACK = .20
CONTRAST = .24
ORDER_LOAD = .28
SKEW_SWEEP = (-.24, 0., .24)
DOSE_SWEEP = (0., .04, .08, .12, .16, .20, .24, .28, .32, .36)
PRIMARY = ("mostly local", "all cross-group")
REPLAY_DATA = "{{ELSEWHERE_TOPOLOGY_DATA}}"


def circular_layout(local_radius, offsets):
    """Give every shop local neighbors and a rotating set of opposite-group links."""
    graph = np.zeros((study.NODES, study.NODES), dtype=bool)
    for i in range(study.GROUP):
        for distance in range(1, local_radius + 1):
            for base in (0, study.GROUP):
                origin = base + i
                other = base + (i + distance) % study.GROUP
                graph[origin, other] = graph[other, origin] = True
        for distance in offsets:
            other = study.GROUP + (i + distance) % study.GROUP
            graph[i, other] = graph[other, i] = True
    return graph


def networks():
    graphs = {
        "near local ring": study.graph("ring", 0),
        "mostly local": study.graph("ring", 4),
        "near local mesh": study.graph("mesh", 0),
        "half cross-group": circular_layout(1, (0, 1)),
        "half cross-group offset": circular_layout(1, (0, 4)),
        "all cross-group": circular_layout(0, (0, 1, 2, 3)),
        "all cross-group offset": circular_layout(0, (0, 2, 5, 7)),
    }
    for adjacency in graphs.values():
        assert np.all(adjacency.sum(axis=1) == 4)
        assert np.array_equal(adjacency, adjacency.T) and not adjacency.diagonal().any()
        reachable = np.zeros(study.NODES, dtype=bool)
        reachable[0] = True
        for _ in range(study.NODES):
            reachable |= adjacency[reachable].any(axis=0)
        assert reachable.all()
    return graphs


def late_work(raw, slack, contrast, keep_aid=True):
    """Change only late external work, then apply the same aid policy across graphs."""
    work = raw.work.copy()
    work[:, study.DUE:] -= slack
    work[:, study.DUE:, :study.GROUP] += contrast / 2
    work[:, study.DUE:, study.GROUP:] -= contrast / 2
    aided = work.copy()
    if keep_aid:
        aided[:, study.DUE:, 0] -= study.AID
    return replace(raw, work=work), replace(raw, work=aided)


def run_pair(prefixes, inputs, scenario, adjacency):
    return tuple(study.simulate_tail(branch, state, scenario, adjacency)
                 for branch, state in zip(inputs, prefixes))


def effects(prefixes, inputs, scenario, adjacency):
    base, aid = run_pair(prefixes, inputs, scenario, adjacency)
    return aid.astype(np.int8) - base


def build_replay(prefixes, tails, early, closing, networks):
    eligible = np.flatnonzero((early[:, -1] <= -1 / study.NODES) &
                              (closing[PRIMARY[0]][:, -1] <= -2 / study.NODES) &
                              (closing[PRIMARY[1]][:, -1] >= 2 / study.NODES))
    assert len(eligible)
    world = int(eligible[0])
    scenes = []
    for label in PRIMARY:
        boards = [np.concatenate((prefix.overloaded[world], tail[world])).tolist()
                  for prefix, tail in zip(prefixes, tails[label])]
        scenes.append({"label": label, "boards": boards, "closing": networks[label]["final"]})
    for first, second in zip(scenes[0]["boards"], scenes[1]["boards"]):
        assert first[:study.DUE] == second[:study.DUE]
    return {"world": world, "scenes": scenes,
            "orders": [prefix.orders[world].tolist() for prefix in prefixes]}


def measure(post):
    groups = post[:, -1].reshape(-1, 2, study.GROUP).mean(axis=2)
    return {
        "final": study.interval(groups.mean(axis=1), 1.96).tolist(),
        "groups": study.interval(groups, 1.96).tolist(),
    }


def confirm(graphs):
    rows = []
    replay = None
    for index, (family, schedule) in enumerate(product(("ring", "mesh"), ("single", "staggered"))):
        seed = REFERENCE_SEED + index
        raw = study.draws(seed, REFERENCE_PAIRS)
        prefixes = study.prefix_pair(raw, family)
        inputs = late_work(raw, SLACK, CONTRAST)
        for branch in inputs:
            np.testing.assert_array_equal(branch.work[:, :study.DUE], raw.work[:, :study.DUE])
        early = (prefixes[1].overloaded.sum(axis=2) - prefixes[0].overloaded.sum(axis=2)) / study.NODES

        case = study.Case(family, schedule, ORDER_LOAD, 0)
        full = {}
        values = {}
        tails = {}
        for label, adjacency in graphs.items():
            base, aid = run_pair(prefixes, inputs, case, adjacency)
            post = aid.astype(np.int8) - base
            values[label] = measure(post)
            if label in PRIMARY:
                if index == 0:
                    tails[label] = (base, aid)
                full[label] = post.mean(axis=2)
                values[label]["series"] = study.interval(np.concatenate((early, full[label]), axis=1), 1.96).tolist()

        difference = full[PRIMARY[1]][:, -1] - full[PRIMARY[0]][:, -1]
        rows.append({"early_network": family, "deadline": schedule, "seed": seed,
                     "networks": values, "cross_minus_local": study.interval(difference, 1.96).tolist()})
        if index == 0:
            replay = build_replay(prefixes, tails, early, full, values)
            zero = replace(case, load=0.0)
            for label in PRIMARY:
                post = effects(prefixes, inputs, zero, graphs[label])
                assert np.all(post <= 0)
                values[label]["no_order_work"] = measure(post)["final"]
    return rows, replay


def sensitivity(graphs):
    size = 8192
    raw = study.draws(SENSITIVITY_SEED, size)
    prefixes = study.prefix_pair(raw, "ring")
    rows = []
    for contrast in SKEW_SWEEP:
        inputs = late_work(raw, SLACK, contrast)
        for load in DOSE_SWEEP:
            case = study.Case("ring", "single", load, 0)
            setting = {}
            for label in PRIMARY:
                setting[label] = measure(effects(prefixes, inputs, case, graphs[label]))["final"]
            rows.append({"contrast": contrast, "order_load": load, "networks": setting})
    return {"rows": rows, "seed": SENSITIVITY_SEED, "pairs": size}


def exploratory_screen(graphs):
    raw = study.draws(SCREEN_SEED, SCREEN_PAIRS)
    prefixes = study.prefix_pair(raw, "ring")
    cases, opposite = 0, []
    backgrounds = product((.08, .14, .20), (0., .12, .24, -.12, -.24), (False, True),
                          ("single", "staggered"))
    for slack, contrast, keep_aid, schedule in backgrounds:
        inputs = late_work(raw, slack, contrast, keep_aid)
        for load in (.04, .08, .12, .16, .20, .24, .28):
            case = study.Case("ring", schedule, load, 0)
            closings = {name: float(effects(prefixes, inputs, case, graph)[:, -1].mean())
                        for name, graph in graphs.items()}
            cases += 1
            low, high = min(closings.values()), max(closings.values())
            if low < -study.MARGIN and high > study.MARGIN:
                opposite.append({"mean_relief": slack, "workload_difference": contrast,
                                 "keep_aid": keep_aid, "deadline": schedule, "order_load": load,
                                 "effects": closings, "balanced_margin": min(-low, high)})
    opposite.sort(key=lambda row: row["balanced_margin"], reverse=True)
    return {"pairs": SCREEN_PAIRS, "seed": SCREEN_SEED, "settings": cases, "opposite": opposite}


def draw(verified, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#a9b6ad", "text.color": "#263530"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.4, 3.55), constrained_layout=True)
    primary = verified["confirmation"][0]["networks"]
    times = np.arange(1, study.ROUNDS + 1)
    split = study.DUE - 1
    left.axvspan(study.DUE, study.ROUNDS + .2, color="#f0f4f1")
    early = 100 * np.array(primary[PRIMARY[0]]["series"])[:study.DUE]
    left.plot(times[:study.DUE], early[:, 0], color="#263530", lw=2)
    left.fill_between(times[:study.DUE], early[:, 1], early[:, 2],
                      color="#263530", alpha=.17, linewidth=0)
    for label, color, style in zip(PRIMARY, ("#287064", "#9c4a32"), ("--", "-")):
        late = 100 * np.array(primary[label]["series"])[split:]
        left.plot(times[split:], late[:, 0], style, color=color, lw=2)
        left.fill_between(times[split:], late[:, 1], late[:, 2], color=color, alpha=.21, linewidth=0)
        rows = [row for row in verified["sensitivity"]["rows"] if row["contrast"] == CONTRAST]
        workload = [row["order_load"] for row in rows]
        trace = 100 * np.array([row["networks"][label] for row in rows])
        right.plot(workload, trace[:, 0], style, color=color, lw=2, label=label.capitalize())
        right.fill_between(workload, trace[:, 1], trace[:, 2], color=color, alpha=.21, linewidth=0)
    for ax in (left, right):
        ax.axhline(0, color="#a9b6ad", lw=.9)
        ax.grid(axis="y", color="#e4eae6", linewidth=.7)
        ax.set_axisbelow(True)
    left.set_title("A   Same shift until the deadline", loc="left", fontweight="bold")
    left.set_xlim(1, 14.2)
    left.set_xticks((1, 4, 8, 11, 14))
    left.set_xlabel("Step")
    left.set_ylabel("Change in overload (percentage points)")
    right.set_title("B   Varying work per order", loc="left", fontweight="bold")
    right.set_xlabel("Work units per order")
    right.set_ylabel("Change at closing (percentage points)")
    right.set_xticks((0., .08, .16, .24, .32))
    right.axvline(ORDER_LOAD, color="#b5c1b8", linestyle=":", lw=1.2)
    right.legend(loc="lower right", fontsize=8.5, frameon=False)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--screen", action="store_true", help="also rerun the original exploratory grid")
    args = parser.parse_args()
    graphs = networks()
    confirmed, replay = confirm(graphs)
    verified = {
        "confirmation": confirmed,
        "pairs_per_confirmation": REFERENCE_PAIRS,
        "sensitivity": sensitivity(graphs),
        "aid_through_closing": True,
        "mean_late_work_reduction": SLACK,
        "late_workload_difference": CONTRAST,
        "work_per_order": ORDER_LOAD,
        "cross_group_edges": {label: int(g[:study.GROUP, study.GROUP:].sum()) for label, g in graphs.items()},
        "edges": {label: np.argwhere(np.triu(g, 1)).tolist() for label, g in graphs.items()},
    }
    if args.screen:
        verified["screen"] = exploratory_screen(graphs)
    figures = args.output / "paper" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    (args.output / "topology-results.json").write_text(json.dumps(verified, indent=2, allow_nan=False) + "\n")
    draw(verified, figures / "topology-reversal.png")
    replay.update({
        "seed": REFERENCE_SEED, "referencePairs": REFERENCE_PAIRS, "deadline": study.DUE,
        "steps": study.ROUNDS, "aidShop": 0, "groupSize": study.GROUP,
        "earlyEdges": np.argwhere(np.triu(study.graph("ring", 0), 1)).tolist(),
    })
    for scene in replay["scenes"]:
        scene["edges"] = verified["edges"][scene["label"]]
        scene["crossEdges"] = verified["cross_group_edges"][scene["label"]]
    template = Path(__file__).with_name("topology.template.html").read_text(encoding="utf8")
    assert template.count(REPLAY_DATA) == 1
    (args.output / "PLAY-NETWORKS.html").write_text(
        template.replace(REPLAY_DATA, json.dumps(replay, separators=(",", ":"), allow_nan=False)),
        encoding="utf8",
    )
    for row in confirmed:
        print(row["early_network"], row["deadline"],
              *([round(100 * v, 3) for v in row["networks"][l]["final"]] for l in PRIMARY),
              [round(100 * v, 3) for v in row["cross_minus_local"]], flush=True)


if __name__ == "__main__":
    main()
