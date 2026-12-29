# Does changing a partner still matter on recorded routes?

The study uses the [UCI incident log](https://doi.org/10.24432/C57S4H) by C. Amaral, M. Fantinato and S. Peres, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The released files contain derived team summaries and simulated comparisons. See [INCIDENTS.md](INCIDENTS.md) for the download command. Use the original ZIP without extracting it.

## Two distinct tests

**Next destination.** Take only the first qualifying team change per ticket in the full log. Learn the most frequent destination of each sending team from March 2016, score April, then learn from April and score May. The baseline predicts the most frequent destination across senders in the training month, excluding the current sender as a possible receiver. Use that baseline for unseen senders. Break ties by smaller numeric team ID. A ticket appears only once. This is a retrospective chronological check of route persistence. It does not predict resolution time or headcount.

**Staffing simulation.** Use all qualifying changes in a month to construct a directed graph. A route counts each distinct ticket once per month. For example, in March, teams 6 and 57 sent two tickets each to teams 5 and 21 respectively. In April those counts fell to zero and one. Meanwhile 6 to 21 rose from zero to four and 57 to 5 from one to two. At a two-ticket cutoff this forms a swap. No claim is made that managers exchanged routes deliberately.

Order records by incident and update counter. Discard a transition if either counter is ambiguous within its incident, either team is unknown, the team is unchanged, time goes backwards, or the reassignment count fails to increase. Equal-minute updates use counter order. A gap in counters can hide intermediate assignments. The time of the second record determines the month. These are changes in recorded responsibility, with no guarantee of physical work transfers.

## Network construction and uncertainty

Use all four-distinct-team patterns A→B and C→D above or at threshold in the earlier graph and below in the next, with A→D and C→B doing the reverse. Keep all other links at their earlier values in the simulator. In-degree and out-degree stay fixed at every node. Both senders receive aid in separate experiments. Different patterns can share links and senders. The later month selects plausible alternatives, so this comparison is retrospective.

| Minimum distinct tickets per route | March to April | April to May |
|---|---:|---:|
| 1 | 127 | 118 |
| 2 | 12 | 10 |
| 3 | 2 | 4 |
| 5 | 0 | 1 |

The two-ticket cutoff excludes singletons while retaining repeated routes. We examined counts before choosing it. Only that cutoff was simulated. Some qualifying switches are close to the cutoff. The sampled motifs need not generalize to stable routes or other organizations.

The earlier graph includes every endpoint of a retained link. Receivers without outgoing partners still serve work but cannot book outbound orders. All other teams use the paper's capacity-limited queue model with the same mean background work of 0.80 in the late shift. Two batches, gamma effort means 0.75 and 1.50. Under frequency routing each outgoing route is weighted by its earlier distinct-ticket count. A replacement inherits the outgoing slot's probability. This preserves sender weights and both unweighted degrees but can change weighted inflow. Uniform routing is a separate check.

Each of 44 sender tests uses 16 batches of 512 paired worlds. Seeds start at first_seed in the CSV and increase by one per batch. Within a draw, share capacity, workloads, offers, release slots and route draws. Check work conservation and replay usual bookings with the worker in each layout, verifying that queues never exceed the corresponding usual queues. The edge change routes work once. This differs from the pressure propagation in the interactive demo.

Each row reports the mean extra-worker minus usual backlog per team on each layout, then the paired difference of those effects (modified minus original). Negative staffing effects favor aid. Intervals use the sample standard deviation of paired differences divided by the square root of 8,192, with a two-sided normal Bonferroni multiplier across 44 × 2 routing rules × 2 order sizes × 2 outcomes × 3 contrasts. A shift excludes zero for the paired gap. A flip requires opposite signs with both staffing intervals excluding zero. Point flips alone are inconclusive. These intervals describe Monte Carlo error conditional on the data and rules. They omit uncertainty in link selection and staff behavior.

## Reproduction

Run from the experiment directory with Python, NumPy, pandas and Matplotlib. The simulation may take several minutes. The last command checks saved results without needing the raw archive.

```sh
python3 handoff_check.py incidents.zip
python3 handoff_study.py incidents.zip
python3 handoff_check.py
```

- [Monthly directed route counts](handoff-links.csv)
- [Prediction counts by sender](handoff-predictions.csv)
- [Paired simulation estimates and intervals](handoff-results.csv)

## Results

The sender rule predicted 795/2,716 April handoffs versus 676 for the baseline and 861/2,727 May handoffs versus 855. In the simulation, 20/44 sender tests under frequency weighting and 26/44 under equal weights had a detectable paired change for at least one measure and order size. Two individual uniform comparisons switched signs by point estimate. Both had staffing intervals spanning zero. None of the 352 comparisons passed the reversal criterion. The maximum absolute estimated gap was 0.001373 work units per team.

This tests one exchanged partner per sender. The earlier synthetic reversals involved four exchanges at the aided site and aligned receiver work. Changing several design choices at once limits comparisons between the experiments.
