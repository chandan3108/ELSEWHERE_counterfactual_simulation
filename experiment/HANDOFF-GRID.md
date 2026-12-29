# How many partner changes matter?

This extends the [single-exchange analysis](HANDOFFS.md) using its [monthly directed route counts](handoff-links.csv), derived from the [UCI incident log](https://doi.org/10.24432/C57S4H) by Amaral, Fantinato and Peres, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No raw ticket records are needed. The staff increase and receiver workloads are simulated.

## What counts as one change?

Suppose the aided team A sends work to B, while C sends work to D. A swap replaces A→B and C→D with A→D and C→B. This replaces one destination for A, rewires two directed links, and leaves each team's in-degree and out-degree unchanged. The original slot keeps its probability. Every alternative is compared directly to the unchanged earlier graph at the same workload.

The 44 earlier tests include multiple swaps for some senders. We group them into 24 sender-months. For each sender we take a largest compatible set of recorded exchanges with distinct receivers, up to four, breaking ties by the first lexicographic combination. Twenty-one sets contain one recorded exchange, three contain two. We extend each set with legal hypothetical exchanges in seeded random order, skipping repeated receivers, self-links and existing replacement links. Only March team 64 has fewer than four outgoing destinations. It contributes three. Every subset is tested. This is exhaustive inside each selected pool, not across every possible rewiring of the network.

## Workload and outcome

Fix a pool. Give each original receiver mean native late arrivals 0.80 minus the offset and its possible replacement 0.80 plus the offset. Other teams have mean 0.80. This holds the sum of means fixed. It also fixes every team's expected workload across all subsets, including the unchanged graph. Gaps between paired receiver means are 0, 0.12, 0.24, 0.36, 0.48, 0.60, 0.72, 0.96 and 1.20 units per step. Some stresses exceed nominal service capacity. These are deliberately aligned model inputs. They do not measure real staff utilization. At zero gap native rates match but incoming routed work can still differ.

Each sender-month shares 16,384 draws across masks, offsets, frequency and uniform routing, mean order sizes 0.75 and 1.50, and average and closing backlog. There are 23 × 16 + 8 = 376 layouts including originals, hence 27,072 estimates. Apply approximate two-sided 95% normal intervals with Bonferroni adjustment across all estimates. A reversal requires both intervals to exclude zero on opposite sides. A practical reversal requires each to clear 0.01 units per team on opposite sides. Counts are descriptive. Tests share both routes and draws. The error bars cover Monte Carlo noise conditional on model choices.

## Why combining swaps works

After booking, each order travels once. Each receiving queue then evolves independently given its own arrivals and capacity. Each swap affects a disjoint pair of receivers. Thus we can sum per-pair changes to the staffing effect for any subset without assuming the queues are linear. For each sender-month the script checks zero, one and all swaps against direct simulation on 16 extra draws, at three workload levels, both routing rules, both sizes and both measurement windows.

## Reproduction

Use Python, NumPy, pandas and Matplotlib. Run from the network experiment directory.

```sh
python3 handoff_grid.py
python3 handoff_grid_report.py
```

The second command alone verifies and plots the saved grid. The CSV field routes lists triples B/C/D in mask order. A is source. Mask s1010 activates the first and third triples. The first recorded triples are supported by the adjacent months under the two-ticket cutoff. The observed_only field refers only to which routes are changed. Even there, workloads are hypothetical. The fields original and estimate give mean backlog with the worker minus mean backlog with usual staffing on the original and alternative layouts respectively. Values below zero favor staffing. The offset column contains half the workload gap. The first_seed column identifies the first NumPy seed in a run of 16 consecutive batches of 1,024 draws.

## What the grid shows

One swap replaces one partner of the aided team. The table gives the smallest **tested gap between receiver means** with a reversal in at least one subset, sender-month, size and outcome. A dash means no qualifying comparison. A blank combination is not evidence that other graphs would fail.

| Allowed changes | Routing | One | Two | Three | Four |
|---|---|---:|---:|---:|---:|
| Selected recorded exchanges only | Ticket frequencies | 0.96 | — | unavailable | unavailable |
| Selected recorded exchanges only | Uniform | 0.72 | 0.72 | unavailable | unavailable |
| Including constructed exchanges | Ticket frequencies | 0.24 | 0.24 | 0.24 | 0.24 |
| Including constructed exchanges | Uniform | 0.36 | 0.12 | 0.12 | 0.12 |

The recorded-only comparison covers 27 selected single exchanges and three two-exchange combinations. The earlier study's 44 single exchanges include incompatible alternatives. The current design holds the entire pool's workload assignment fixed even for a single swap. A gap of 0.72 corresponds to 0.44 versus 1.16 in mean native work per step. The 0.96 gap means 0.32 versus 1.28. These high rates are stress tests.

Across 25,344 nonbaseline contrasts, 1,243 satisfy the simultaneous sign criterion and none satisfies the two-sided practical margin. Thirteen of 24 sender-months have at least one reversal. These counts pool dependent comparisons and are not population probabilities. No setting with equal native means reversed. Some comparisons cease to reverse as the gap increases. The grid cannot locate a continuous threshold or guarantee that an extra exchange helps produce a reversal.

## Independent draws

Run `python3 handoff_confirm.py` after the grid to recreate [the four fresh checks](handoff-confirm.csv). Select the smallest gap then fewest swaps, the fewest swaps then smallest gap, and the smallest gap within each routing rule for selected recorded exchanges only. Ties use month, source, mask, rule where applicable, order size and outcome in ascending order. Run the full queues for 32,768 new paired worlds each. Bonferroni adjustment covers eight staffing effects. These checks address Monte Carlo error, not transfer to new organizations.
