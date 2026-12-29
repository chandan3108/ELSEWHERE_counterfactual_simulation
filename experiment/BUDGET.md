# ELSEWHERE matched-history and simulation budget study

Open **ELSEWHERE-budget.html** to see the two futures at the checkpoint. Choose an early verdict, then select **Reveal endings**. The second chart compares all four decision methods under the same compute budget.

## 1. Two futures with the same early evidence

Both futures use the ring network, the same randomly drawn workload, the same first eight steps, and lighter late background work. The stored overload histories, orders, queues, and checkpoint workloads match exactly. The only change between the futures is whether the temporary aid on the treated board ends at step 8 or continues. Each comparison uses **16,384 paired worlds**.

| Future | Final change in share of overloaded shops with aid | Approximate 95% Monte Carlo interval |
| --- | ---: | ---: |
| Aid ends at the deadline | +4.21 percentage points | +4.06 to +4.35 |
| Aid continues | −3.49 percentage points | −3.67 to −3.31 |

The sign describes the change relative to the paired no-aid board. Both effects clear the study's half-point decision margin in opposite directions. When the later aid schedule is hidden, the early data have the same distribution in these two futures. Any decision based on that data alone must have the same distribution of answers in both. With equally likely futures and a forced choice of helps or harms, its average accuracy is 50%. This is a constructed test of evidence limits in the model.

## 2. Which runs are worth finishing?

The budget comparison uses a ring with staggered deadlines and a mesh with one deadline. Neither configuration was used to train the early prediction rules. For each, the test suites contain standard late work, lighter late work with aid ending or continuing, late rain, and fatigue that changes order acceptance. There are 18 trial seeds per condition. The same seed is reused across related conditions and methods so comparisons share exogenous events.

A block of full simulation completes 82 pairs. A continuation block starts 112 pairs, pauses at the checkpoint, and finishes 42. All methods use 36,736 shop updates per block. Results from the first 4, 8, 16, or 32 independent blocks give the fixed-budget curves. The block means give pointwise approximate t intervals. Recorded coverage measures how often an interval contains the high-precision full-run reference point. The benchmark shares prefixes across methods and reports the simulation updates each would execute on its own. Fitting the continuation rules used 4,816,896 additional shop updates once. The budget curves measure simulation updates rather than wall time.

| Shop updates per decision | Full runs correct | Random correct | Shop states correct | Shop states and links correct |
| ---: | ---: | ---: | ---: | ---: |
| 146,944 | 145 / 180 | 133 / 180 | 124 / 180 | 133 / 180 |
| 293,888 | 165 / 180 | 161 / 180 | 159 / 180 | 159 / 180 |
| 587,776 | 177 / 180 | 168 / 180 | 172 / 180 | 172 / 180 |
| 1,175,552 | 180 / 180 | 178 / 180 | 177 / 180 | 179 / 180 |

The remaining verdicts in this run were unclear. Full runs gave the most correct verdicts and smallest mean absolute error at each budget. Coverage varied by method and budget. At the original 293,888-update budget, both full runs and link-informed continuation contained the reference in 171 of 180 trials.

## 3. A precision check on uniform continuation

Let the true late effect of a pair be Y, and let P be its fixed forecast from the early states. Uniform continuation averages P over all n started pairs, then adds the average Y minus P over m uniformly selected completions. Its variance is Var(Y)/n + (1/m − 1/n) Var(Y − P). This follows by expanding the variance with the m selected pairs as a simple random subset of independent pairs. A full-run mean based on k completed pairs has variance Var(Y)/k.

At this study's sampling ratio, n = 112, m = 42, and k = 82. Uniform continuation needs its early forecast to remove more than **78.0%** of the outcome variance to improve mean precision at equal cost. The best of the tested forecasts removed roughly **2.7%** on any held-out condition. The threshold applies to uniform continuation at this ratio. The uncertainty-guided rules are assessed by the empirical comparison above.

The two findings are distinct. Hidden late rules can make early evidence incapable of identifying the sign, even with a complete checkpoint. In these tested scenarios, the supplied forecasts also explain too little pair-level variability to make uniform continuation competitive. The results apply to the stated simulated environments and budgets.

## Reproduce

From this directory, run the following with Python and NumPy.

    python3 budget_study.py

The command writes **ELSEWHERE-budget.html** and **budget-results.json**. The JSON contains the matched trajectories, held-out references, forecast diagnostics, and every interval and verdict used in the comparison.
