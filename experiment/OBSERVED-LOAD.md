# What changes when team workloads come from the log?

The [source data](https://doi.org/10.24432/C57S4H) are the UCI incident log by Amaral, Fantinato and Peres, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This package contains transformed team-level aggregates. It excludes the raw log. The observed variables are ticket volumes, team identifiers, assignment records and dates. The staffing changes, service rates and resulting queues are simulated.

## Follow one example

In March, team 72 sent tickets to team 54. A pattern in the next month's records supports swapping that destination with team 55's destination, team 24. In March team 54 took 79 initial tickets and team 24 took 298. In the replay the worker allows team 72 to book more work. Sending that work to a team already receiving many orders can offset the worker's direct benefit.

With larger jobs and equal routing probabilities, the extra worker reduced closing backlog by 0.00086 work units per team on the original map and increased it by 0.00117 after the exchange. Both estimates are far inside the ±0.01 practical band. These are fresh simulations of one contrast. We cannot infer what a real extra worker would have achieved.

## How intake was measured

1. Select each ticket's earliest recorded update by its update counter. Count it once by opening month and initial team, excluding ambiguous first counters, missing team IDs and teams outside that month's two-ticket network. Include no handoffs in the intake counts. The separate routing graph captures those.
2. March retained 8,387 of 8,995 tickets and April 7,691 of 7,934. Respectively, 607 and 238 had no initial team, one and five fell outside the graph and no initial counter was ambiguous. Team 70 accounted for 4,346 and 4,237 retained tickets.
3. Use each team's retained count as its input weight. As a second profile, divide the count by the number of distinct known assignee IDs appearing on the team's updates that month. One team had no known assignee and zero intake. Its divisor was set to one. The IDs need not represent equivalent full-time workers.
4. Multiply each weight by 0.8 divided by that month's mean weight across graph nodes. Keep these relative differences in expected background arrivals through the eight late steps. Leave the opening, booking and service rules fixed. Zero initial tickets means zero native arrivals in this test. Transfers are still possible.

The log does not measure service effort, staffing schedules or unrecorded demand. A large intake team may do triage, have more staff or handle easier tickets. In the count profile, the busiest team's scaled rate exceeds 26 times nominal capacity. Rates are model inputs, not observed utilization. Profiles are retrospective. The analysis does not establish causal effects.

## Design and uncertainty

The original 44 single exchanges, three compatible double exchanges and 322 alternatives that include constructed routes give 369 changes. Each is paired with its unchanged sender-month graph. Two input profiles × two routing rules × two job sizes × two outcome windows give 16 comparisons per change. The 24 sender-months each reuse one baseline per condition. Bonferroni correction covers (369 + 24) × 16 = 6,288 estimates with approximate simultaneous 95% normal intervals across 16,384 shared random draws per sender-month. Dependence between comparisons rules out interpreting their fraction as a population frequency.

Take backlog with the worker minus usual backlog per team. A sign reversal needs the two staffing intervals on opposite sides of zero. For a practical reversal both intervals must clear the pre-existing ±0.01 margin. That is one percent of one step's nominal capacity per team. No field cost threshold is available.

| Changed routes | Input | Comparisons | Sign reversals | Practical reversals |
|---|---|---:|---:|---:|
| Recorded patterns | Ticket counts | 376 | 2 | 0 |
| Recorded patterns | Per assignee | 376 | 8 | 0 |
| Includes constructed | Ticket counts | 2,576 | 52 | 0 |
| Includes constructed | Per assignee | 2,576 | 49 | 0 |

All ten recorded-pattern cases involve sender 72 in March and four exchanges. All ten repeated in the same direction in full replays using 65,536 fresh paired draws and adjusted intervals across 20 estimates. A fresh seed checks simulation variability, not generalization to another company. The much smaller 0.001 margin would qualify 19 constructed comparisons only. None clear 0.005. All 5,904 simultaneous upper limits on the smaller opposite effect are below 0.005.

## Why practical reversals are difficult

A full reversal across both margins needs a swing greater than 0.02 per team. In this queue model each extra order transfers once. After receiving a unit of extra work, any queue's excess over its partner run can never exceed that unit's contribution. The worker changes only the sender's bookings. Exchanges preserve that sender's incoming routes, and unchanged destinations cancel from the comparison. On either map the excess backlog at changed receivers lies between zero and the same total extra routed work. Thus the absolute difference in staffing effects cannot exceed the expected extra routed work per team.

In a million independent single-team openings the worker enabled 0.973673 extra orders on average. The number is bounded between zero and six. A one-sided [Hoeffding limit](https://doi.org/10.1080/01621459.1963.10500830) gives 0.981017 rounded up at 95% confidence. Multiply by the probability mass of the changed routes and mean order size, then divide by team count. This is a **separate simulation bound** shared by every layout. It is at most 0.00755 for the recorded patterns. It falls below 0.02 in 1,472 of 1,476 routing, size and map combinations. The four remaining combinations are hypothetical. The bound applies to these one-transfer rules, not the earlier threshold model.

## Reproduce

Use Python 3, NumPy, pandas and Matplotlib. The following commands start with the saved team summaries. Pass the downloaded archive from [INCIDENTS.md](INCIDENTS.md) to the first command as an optional argument to rebuild those summaries. Run in a copy to preserve original results.

```sh
python3 observed_load.py
python3 observed_bound.py
python3 observed_confirm.py
python3 observed_verify.py
python3 observed_figure.py
```

For a quick check on saved data run only `python3 observed_verify.py`. It compares the factorized queue implementation to direct replays on 16 independent draws per layout. Every changed receiver pair is disjoint within a layout and receives no subsequent transfers from other altered queues. This permits exact addition of separate pair contributions. The larger confirmation runs bypass that shortcut.

- [Team inputs](observed-teams.csv) give monthly ticket counts, distinct IDs and scaled rates.
- [Main estimates](observed-results.csv) give original and alternative staffing effects and adjusted intervals. The fields lower and upper bound the smaller of the two oppositely directed effects, taking the stronger orientation. Routes use the B/C/D notation in [the grid notes](HANDOFF-GRID.md). The source is A.
- [Fresh draws](observed-confirm.csv) cover all ten recorded-pattern hits.
- [Bound calculations](observed-bound.csv) give route shares, expected extra bookings and the upper limits.
