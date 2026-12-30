"""Render manuscript figures from the checked-in simulation outputs."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "figures"
BLUE = "#405a99"
GOLD = "#a56822"
MINT = "#137d68"
CORAL = "#b34c43"
INK = "#202a3e"
GRID = "#e0e6ef"
LAYOUTS = ("mostly local", "all cross-group")
LAYOUT_STYLE = ((MINT, "--", "Mostly local"), (CORAL, "-", "Cross-group"))

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#98a2b2",
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK,
    "ytick.color": INK, "pdf.fonttype": 42,
})


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf8"))


def panel(width=3.45, height=2.11):
    return plt.subplots(figsize=(width, height), layout="constrained")


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=.65)
    ax.set_axisbelow(True)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)


def spread(ax, xs, values, color, line, label):
    values = 100 * np.asarray(values)
    ax.plot(xs, values[:, 0], line, lw=1.5, color=color, label=label)
    ax.fill_between(xs, values[:, 1], values[:, 2], color=color, alpha=.19, linewidth=0)


def reversal(data):
    figure, (left, right) = plt.subplots(1, 2, figsize=(7.15, 2.25), layout="constrained")
    focus = data["confirmation"][0]["networks"]
    t = np.arange(1, 15)
    left.axvspan(8, 14, color="#edf1f7")
    spread(left, t[:8], focus[LAYOUTS[0]]["series"][:8], INK, "-", "Shared opening")
    sensitivity = [row for row in data["sensitivity"]["rows"]
                   if row["contrast"] == data["late_workload_difference"]]
    right.axvline(data["work_per_order"], color="#8a93a4", lw=.8, ls=":")
    for label, (color, line, name) in zip(LAYOUTS, LAYOUT_STYLE):
        spread(left, t[7:], focus[label]["series"][7:], color, line, name)
        spread(right, [row["order_load"] for row in sensitivity],
               [row["networks"][label] for row in sensitivity], color, line, name)
    left.set(title="(a) Shared history, different endings", xlabel="Simulation step",
             ylabel="Overload change (pp)", xticks=[1, 4, 8, 11, 14])
    right.set(title="(b) Sensitivity to order workload", xlabel="Work per accepted order",
              ylabel="Closing effect (pp)", xticks=[0., .08, .16, .24, .32])
    for ax in (left, right):
        style(ax)
        ax.axhline(0, color="#818da5", alpha=.8, lw=.75)
    right.legend(frameon=False, loc="lower right", handlelength=2.2, fontsize=7.2)
    save(figure, "late-reversal.pdf")


def scale(data):
    fig, ax = panel(height=2.28)
    ax.axvspan(-.5, .5, color="#e9eef6", zorder=0)
    ax.axvline(0, color="#818da5", lw=.8)
    for group_index, group in enumerate(data["results"]):
        ys = np.arange(len(group["tests"])) + 7 * group_index
        for key, (color, _, label), marker in zip(LAYOUTS, LAYOUT_STYLE, ("o", "s")):
            values = 100 * np.array([row["effects"][key] for row in group["tests"]])
            mean, low, high = values.T
            ax.errorbar(mean, ys, xerr=[mean - low, high - mean], linewidth=.85, capsize=1.9,
                        color=color, fmt=marker, ms=3.4, label=label if group_index == 0 else None)
    ax.set(yticks=(2.5, 9.5), yticklabels=("16 shops", "32 shops"), xlabel="Closing effect (pp)")
    ax.invert_yaxis()
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.0),
              fontsize=7.1, ncol=2, columnspacing=.8)
    ax.set_ylim(13.1, -.9)
    save(fig, "network-scale.pdf")


def budget(data):
    fig, ax = panel(height=2.0)
    budgets = data["budgets"]
    styles = [
        (INK, "o", "-", "Full runs"), (GOLD, "s", ":", "Uniform"),
        (BLUE, "^", "--", "States"), (MINT, "D", "-.", "States + links"),
    ]
    for i, (color, symbol, line, legend) in enumerate(styles):
        values = [100 * b["table"][i]["mae"] for b in budgets]
        ax.plot(range(4), values, marker=symbol, color=color, label=legend,
                linestyle=line, lw=1.35, ms=3.3)
    style(ax)
    ax.set_xticks(range(4), ["147k", "294k", "588k", "1.18M"])
    ax.set(xlabel="Shop updates per decision", ylabel="Mean absolute error (pp)")
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=6.8,
              handlelength=1.7, columnspacing=.66)
    save(fig, "budget-error.pdf")


def forecast(checkpoint, oracle):
    fig, ax = panel(height=2.45)
    steps = sorted({entry["cutoff"] for entry in checkpoint["rows"]})
    observed = [[r for r in checkpoint["rows"] if r["cutoff"] == step] for step in steps]
    ideal = [[r for r in oracle["rows"] if r["cutoff"] == step] for step in steps]
    r = [max(row[method]["variance_removed"] for row in records for method in ("state", "links"))
         for records in observed]
    fit = np.array([max(row["variance_explained"] for row in records) for records in ideal])
    upper = np.array([max(row["approximate_upper"] for row in records) for records in ideal])
    floor = [rows[0]["floor"] for rows in ideal]
    split = [rows[0]["threshold"] for rows in observed]
    ax.plot(steps, split, ":", color=CORAL, lw=1.25, label="Tested split")
    ax.plot(steps, floor, "--", color=GOLD, lw=1.4, label="Floor for any split")
    ax.plot(steps, fit, "o-", color=BLUE, label="Best ideal forecast", ms=3.7)
    ax.fill_between(steps, fit, upper, color=BLUE, alpha=.16, linewidth=0)
    ax.plot(steps, r, "s-", color=MINT, label="Best fitted forecast", ms=3.5)
    style(ax)
    ax.set(ylim=(0, 1.02), xticks=steps, xlabel="Steps elapsed",
           ylabel="Variance removed")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0%}"))
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=2,
              fontsize=6.7, handlelength=1.8, columnspacing=.9)
    save(fig, "forecast-frontier.pdf")


def partner_control(data):
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.15, 2.37), layout="constrained")
    entries = data["partner_swaps"]
    focus = entries[1]["scenarios"][1]
    keys = tuple(focus["edges"])
    labels = ("Worker linked to quieter shops", "Worker linked to busier shops")
    for position, (label, color, marker) in enumerate(zip(labels, (MINT, CORAL), ("s", "o"))):
        offset = -.12 if position == 0 else .12
        main = [entry["scenarios"][1]["endogenous"][keys[position]]["adjusted_final"] for entry in entries]
        cases = [
            entries[1]["scenarios"][0]["endogenous"],
            focus["endogenous"], focus["same_queue"], focus["finite_service"]
        ]
        variants = [row[keys[position]]["adjusted_final"] for row in cases]
        for ax, rows in ((left, main), (right, variants)):
            mean, low, high = (100 * np.asarray(rows)).T
            ordinal = np.arange(len(rows)) + offset
            ax.errorbar(mean, ordinal, xerr=[mean - low, high - mean], fmt=marker, color=color,
                        label=label, capsize=2, markersize=3.6, linewidth=1)

    for ax in (left, right):
        ax.set_xlabel("Closing change in overload (pp)")
        ax.axvspan(-.5, .5, color="#e9eef6", zorder=0)
        ax.axvline(0, color=INK, linewidth=.75)
        ax.invert_yaxis()
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        style(ax)
    left.set(title="A · Equal link counts and local networks",
             yticks=range(6), yticklabels=["16 ring, single", "16 ring, staggered",
                                         "16 mesh, single", "16 mesh, staggered",
                                         "32 ring, single", "32 ring, staggered"])
    left.set_xlim(-1.02, 1.32)
    handles, legend = left.get_legend_handles_labels()
    fig.legend(handles, legend, frameon=False, loc="outside lower center", fontsize=7.2,
               ncol=2, handlelength=1.4, columnspacing=1.4)
    right.set(title="B · Queue and service controls",
              yticks=range(4), yticklabels=["Matched receiver load", "Uneven receiver load",
                                          "Equalized queues", "Finite service"])
    save(fig, "partner-mechanism.pdf")


def placement_boundary(data):
    fig, ax = panel(height=2.03)
    rows = data["sweep"]["rows"]
    data_for = {(row["group_workload_difference"], row["work_per_order"]): row for row in rows}
    work = sorted({row["work_per_order"] for row in rows})
    groups = sorted({row["group_workload_difference"] for row in rows})
    low_high = {"−": 0, "?": 1, "+": 2}
    colors = [["#cae9df", "#eaf3ee", "#b9d5f3"],
              ["#eaf3ee", "#edf0f5", "#f0e5e6"],
              ["#b9d5f3", "#f0e5e6", "#ffd9d1"]]

    def sign(estimate):
        return "−" if estimate[2] < 0 else "+" if estimate[1] > 0 else "?"

    for i, imbalance in enumerate(groups):
        for j, load in enumerate(work):
            selected = data_for[(imbalance, load)]
            a, b = (sign(interval) for interval in selected["effects"].values())
            ax.add_patch(plt.Rectangle((j - .48, i - .46), .96, .92,
                                       facecolor=colors[low_high[a]][low_high[b]], linewidth=0))
            ax.text(j, i, a + " / " + b, ha="center", va="center", fontsize=9,
                    weight="bold" if {a, b} == {"−", "+"} else "regular")
    ax.set(xlim=(-.5, len(work)-.5), ylim=(-.5, len(groups)-.5),
           xticks=range(len(work)), xticklabels=[f"{v:.2f}" for v in work],
           yticks=range(len(groups)), yticklabels=[f"{v:.2f}" for v in groups],
           xlabel="Work per order", ylabel="Group workload difference")
    ax.tick_params(length=0)
    save(fig, "placement-boundary.pdf")




def holdout(data):
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.15, 2.44), layout="constrained")
    rows = data["rows"]
    conditions = (("aligned", "persistent", "Aligned · persistent"),
                  ("shuffled", "persistent", "Shuffled · persistent"),
                  ("aligned", "finite", "Aligned · three-step"),
                  ("shuffled", "finite", "Shuffled · three-step"))
    for ord_y, (assignment, service, _) in enumerate(conditions):
        outcomes = [v for row in rows if row["swaps"] == 4 for v in row["variants"]
                    if v["service"] == service and v["workload_assignment"] == assignment]
        confirmed = sum(v["reversal_adjusted"] for v in outcomes)
        practical = sum(v["reversal_practical"] for v in outcomes)
        left.barh(ord_y, len(outcomes), color="#eaf0f8", height=.56)
        left.barh(ord_y, confirmed, color="#6a87b4", height=.56)
        left.barh(ord_y, practical, color="#25467a", height=.56)
        left.text(confirmed + .45, ord_y, f"{confirmed}", ha="left", va="center", fontsize=8)
        if practical:
            left.text(practical / 2, ord_y, f"{practical}", ha="center", va="center", color="white", fontsize=7)
    left.set(title="A · Reversals with four partner swaps", xlim=(0, 27), xticks=[0, 6, 12, 18, 24],
             yticks=range(len(conditions)), yticklabels=[label for _, _, label in conditions],
             xlabel="Confirmed reversals (of 24)\nDark segment clears the ±0.5 pp margin")
    left.invert_yaxis()
    left.spines["left"].set_visible(False)
    left.tick_params(axis="y", length=0)

    focus = {swaps: 100 * np.asarray([v["closing"] for row in rows if row["swaps"] == swaps
                                     for v in row["variants"] if v["service"] == "finite" and
                                     v["workload_assignment"] == "aligned"])[:, :, 0] for swaps in (2, 4)}
    x_effects, y_effects = np.concatenate(list(focus.values())).T
    xlo, xhi = min(-2., x_effects.min()) - .25, max(1., x_effects.max()) + .25
    ylo, yhi = min(-2., y_effects.min()) - .40, max(1., y_effects.max()) + .20
    for x, y, width, height in ((xlo, 0, -xlo, yhi), (0, ylo, xhi, -ylo)):
        right.add_patch(plt.Rectangle((x, y), width, height, facecolor="#e9f0f9", linewidth=0))
    right.axhline(0, color="#768297", lw=.75)
    right.axvline(0, color="#768297", lw=.75)
    for value in (-.5, .5):
        right.axhline(value, color="#bbc4d2", lw=.65, ls="--")
        right.axvline(value, color="#bbc4d2", lw=.65, ls="--")
    for swaps, color, marker in ((2, GOLD, "o"), (4, MINT, "^")):
        right.scatter(*focus[swaps].T, s=21, c=color, marker=marker, alpha=.78, linewidth=0, label=f"{swaps} swaps")
    right.set(title="B · Aligned, three-step service",
              xlim=(xlo, xhi), ylim=(ylo, yhi), xticks=[-4, -3, -2, -1, 0, 1], yticks=[-2, -1, 0, 1],
              xlabel="Effect with busier partners (pp)", ylabel="Effect with quieter partners (pp)")
    right.legend(frameon=False, loc="lower right", fontsize=7, handletextpad=.15, borderaxespad=.45)
    save(fig, "holdout-reversals.pdf")



def queue_path(equal, gap):
    figure, axes = plt.subplots(1, 2, figsize=(7.15, 2.38), sharey=True, layout="constrained")
    panels = ((equal, "aligned", "A · Equal group workload means"),
              (gap, "origin_busier", "B · Busier originating group"))
    late_steps = equal["opening_steps"] + np.arange(1, equal["late_steps"] + 1)
    for ax, (data, workload, title) in zip(axes, panels):
        cases = [v for row in data["rows"] for v in row["variants"]
                 if (v["workloads"], v["order_effort_mean"], v["release"]) == (workload, 1.5, "two_batches")]
        ax.axhline(0, color="#8490a5", lw=.8)
        for due in (late_steps[0], late_steps[2]):
            ax.axvline(due, color="#b2bcc9", lw=.75, ls=":")
        for i, color, marker, label in ((0, CORAL, "o", "Worker linked to busier shops"),
                                        (1, MINT, "s", "Worker linked to quieter shops")):
            values = np.asarray([v["layouts"][i]["late_series"] for v in cases])[:, :, 0]
            low, mid, high = np.quantile(values, (.25, .50, .75), axis=0)
            ax.fill_between(late_steps, low, high, color=color, alpha=.15, linewidth=0)
            ax.plot(late_steps, mid, color=color, marker=marker, ms=3.5, lw=1.25, label=label)
        ax.set(title=title, xlabel="Step of the shift", xticks=late_steps,
               xlim=(late_steps[0] - .1, late_steps[-1] + .1))
        style(ax)
    axes[0].set_ylabel("Staffing effect on backlog\n(work units per shop)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, loc="outside lower center", ncol=2,
                  fontsize=7.25, handlelength=1.4, columnspacing=1.3)
    save(figure, "queue-through-shift.pdf")


def probes(data):
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.15, 2.30), layout="constrained")
    ring, mesh = data["results"]
    ring_scored = len(data["scenarios"]) - ring["graph_information"][0]["unscored"]
    mesh_scored = len(data["scenarios"]) - mesh["graph_information"][0]["unscored"]
    for label, color, marker in (("graph only", GOLD, "s"), ("graph and service", BLUE, "o")):
        rows = [row for row in ring["graph_information"] if row["questions"] == label]
        left.plot([r["budget_probes"] for r in rows],
                  [100 * r["correct"] / ring_scored for r in rows],
                  color=color, marker=marker, label=label.capitalize(), lw=1.4, ms=3.7)
    left.set(title="A · Correct decisions from inspection", xlabel="Maximum fields revealed",
             ylabel="Scoreable ring regimes (%)", xticks=range(6), ylim=(0, 66))
    left.legend(frameon=False, loc="upper left", fontsize=7.1)

    for cap, method, label, color, marker, line in (
        (2, "full", "Full rollouts", INK, "o", "-"),
        (2, "targeted", "Up to two fields", GOLD, "s", ":"),
        (5, "targeted", "Up to five fields", BLUE, "^", "--"),
    ):
        rows = [row for row in mesh["budgets"] if row["cap"] == cap and row["budget"] == 512]
        right.plot(range(len(rows)), [100 * r["methods"][method]["correct"] /
                                     (mesh_scored * data["trial_seeds_per_opening"]) for r in rows],
                   color=color, marker=marker, label=label, linestyle=line, lw=1.4, ms=3.7)
    right.set(title="B · With remaining budget for rollouts",
              xlabel="Assumed cost per field (full-pair units)",
              ylabel="Scoreable mesh trials (%)", ylim=(0, 66))
    right.set_xticks(range(len(rows)), [str(row["probe_price"]) for row in rows])
    right.legend(frameon=False, loc="center right", fontsize=7.1)
    for ax in (left, right):
        style(ax)
    save(fig, "paid-observations.pdf")


def main():
    reversal(load("topology-results.json"))
    scale(load("scale-results.json"))
    budget(load("budget-results.json"))
    forecast(load("checkpoint-results.json"), load("oracle-results.json"))
    partner_control(load("placement-results.json"))
    placement_boundary(load("placement-results.json"))
    holdout(load("holdout-results.json"))
    probes(load("observation-results.json"))
    queue_path(load("queue-results.json"), load("queue-gap-results.json"))


if __name__ == "__main__":
    main()
