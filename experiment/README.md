# Experiment guide

[Paper](../ELSEWHERE-paper.pdf) · [Overview](../ELSEWHERE-brief.pdf) · [Repository home](../README.md)

Start with [the live partner swap](https://chandan3108.github.io/ELSEWHERE_counterfactual_simulation/experiment/PLAY-PARTNERS.html). The HTML replays run locally and include the data for their selected shifts. They illustrate the first model. The queue and service-log experiments use Python.

Run commands from this directory after installing the [dependencies](../requirements.txt). The scripts read their inputs beside the code and replace generated files when rerun. Use a separate checkout to keep the saved runs intact.

## Replays

| Open locally | What changes |
| --- | --- |
| `PLAY-PARTNERS.html` | Who works with whom after the deadline. This is the example in Figure 1. |
| `PLAY-NETWORKS.html` | How many links connect the two groups. |
| `PLAY-ELSEWHERE.html` | Whether the worker stays. See [SHIFT.md](SHIFT.md). |
| `ELSEWHERE.html` | The original two-link experiment. |
| `ELSEWHERE-weather.html` | When a common delay hits. See [WEATHER.md](WEATHER.md). |
| `ELSEWHERE-fatigue.html` | How fatigue changes later work. See [FATIGUE.md](FATIGUE.md). |
| `ELSEWHERE-budget.html` | How early a verdict is possible. See [BUDGET.md](BUDGET.md). |

The builders fill `topology.template.html` for both network replays, `demo.template.html` for the original, weather and fatigue studies, and `budget.template.html` for the budget replay. `shift_demo.py` combines `shift.template.html` and `print-shop.webp` for the staffing choice.

## Simulations and saved results

| Python file | Output | Question |
| --- | --- | --- |
| `study.py` | `results.json` | Does moving two links change the outcome? |
| `topology_study.py` | `topology-results.json` | Which settings produce opposite outcomes? |
| `scale_study.py` | `scale-results.json` | Does the result survive a larger network? |
| `placement_study.py` | `placement-results.json` | What happens if only partner identities change? |
| `holdout_study.py` | `holdout-results.json` | What happens on new maps chosen before seeing outcomes? |
| `pairing_sensitivity.py` | `pairing-sensitivity-results.json` | Do fewer swaps or a floor on workload matter? |
| `queue_study.py` | `queue-results.json`, `queue-gap-results.json`, `queue-textile-results.json` | What changes when unfinished work carries over? |
| `weather_study.py`, `fatigue_study.py` | `weather-results.json`, `fatigue-results.json` | How sensitive are decisions to shared delays and fatigue? |
| `budget_study.py` | `budget-results.json` | Which sampling method resolves the most decisions at equal cost? |
| `checkpoint_study.py`, `oracle_study.py` | `checkpoint-results.json`, `oracle-results.json` | How much uncertainty remains at each checkpoint? |
| `observation_study.py` | `observation-results.json` | What is the value of learning future links or service rules? |
| `cost_profile.py` | `cost-results.json` | How long do the estimators take on the test machine? |

`textile-order-profile.json` contains job counts and processing times derived from [Duygu Yilmaz Eroglu's scheduling data](https://doi.org/10.5281/zenodo.15487235) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only order sizes use these data.

## Ticket records and handoffs

Follow the linked notes for inputs, commands and assumptions. The summaries come from the [UCI incident log](https://doi.org/10.24432/C57S4H) by Amaral, Fantinato and Peres, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

| Notes | Scripts | Saved files |
| --- | --- | --- |
| [Daily backlog](INCIDENTS.md) | `incident_windows.py` reconstructs ticket counts. | `incident-windows.csv` |
| [Team routes](HANDOFFS.md) | `handoff_study.py` extracts links and simulates swaps. `handoff_check.py` tests next-month predictions and checks saved estimates. | `handoff-links.csv`, `handoff-predictions.csv`, `handoff-results.csv` |
| [Partner count and workload](HANDOFF-GRID.md) | `handoff_grid.py` runs the sweep. `handoff_grid_report.py` checks and plots it. `handoff_confirm.py` reruns selected examples. | `handoff-grid.csv`, `handoff-confirm.csv` |
| [Observed intake](OBSERVED-LOAD.md) | `observed_load.py` builds team profiles and simulates both inputs. `observed_confirm.py` rechecks the reversals. | `observed-teams.csv`, `observed-results.csv`, `observed-confirm.csv` |
| [Effect size](OBSERVED-LOAD.md) | `observed_bound.py` calculates the bound. `observed_verify.py` checks the estimates against full queues. `observed_figure.py` draws Figure 8. | `observed-bound.csv` |

## Run the simulation studies

For a quick check, run `python3 verify_results.py`. It checks the replay, saved network comparisons, queue results and budget table. For the longer runs use the following commands. Timings depend on the machine.

```sh
python3 study.py
python3 weather_study.py
python3 fatigue_study.py
python3 budget_study.py
python3 shift_demo.py
python3 checkpoint_study.py
python3 topology_study.py --screen
python3 oracle_study.py
python3 scale_study.py
python3 placement_study.py
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 holdout_study.py
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 pairing_sensitivity.py
python3 observation_study.py
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 cost_profile.py
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 queue_study.py
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 queue_study.py --group-gaps
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 queue_study.py --textile
python3 paper/make_figures.py
```

## Build the paper

The [paper folder](paper/) holds `ELSEWHERE-paper.tex`, `ELSEWHERE-references.tex`, `ELSEWHERE-brief.tex` and `make_figures.py`. The [figures folder](paper/figures/) contains the two screenshots from steps 8 and 14 and the plots named for each analysis. The supplied figures are sufficient to compile both documents. With Tectonic installed, run from `experiment/`:

```sh
cd paper
tectonic ELSEWHERE-paper.tex
tectonic ELSEWHERE-brief.tex
```

Local builds appear beside the source. The PDFs at the repository root are the reading copies.
