# ELSEWHERE weather stress test

Open **ELSEWHERE-weather.html** in a browser. Choose the rain timing and late background workload. Use **Jump to rain** to see the shared delay event. The boards on either side show the same simulated town with and without temporary aid.

## Why this test

In the first standard-load network, about 97% of shops were overloaded at the final step. A system near that ceiling can hide differences between policies. This experiment asks what changes when the ordinary workload leaves more room for recovery, and what happens when a shared rain delay lands on top of that.

## Controlled comparison

- The two aid histories are simulated through step 7. Each background and weather choice starts from exactly those histories, including the same queues and workloads at the checkpoint.
- Beginning at step 8, lighter background work subtracts 0.14 model units, one standard deviation of the original workload draws, at each shop. Standard work uses the original workload.
- Rain adds 0.12 workload units to the east shops for two steps. It starts at step 8 or step 10. The no-aid and aid boards receive the same event.
- The ring network with one deadline is the primary case. A staggered deadline and a different local network structure check how the finding transfers within the synthetic model. Each of 18 conditions uses 8,192 paired worlds, with matched inputs across layouts and weather choices.
- The primary outcome is the final share of overloaded shops with aid minus the share without aid. Effects above +0.5 percentage points count as meaningful harm when the entire pointwise interval clears the margin. We also record average effects over the six steps after the checkpoint.

## What changed

In the primary ring case with near links, the early aid effect is identical across conditions. The final effect depends on how much ordinary work arrives after the first deadline.

| Late workload and weather | Overloaded without aid | Overloaded with aid | Effect of aid |
| --- | ---: | ---: | ---: |
| Standard, clear | 97.17% | 97.52% | +0.34 pp |
| Lighter, clear | 64.50% | 68.88% | +4.38 pp |
| Lighter, rain at step 8 | 68.32% | 72.49% | +4.17 pp |
| Lighter, rain at step 10 | 72.33% | 76.15% | +3.82 pp |

The paired change in the final aid effect, going from standard to lighter work under clear skies, was **+4.04 percentage points**, with an approximate 95% Monte Carlo interval of **+3.84 to +4.24**. Lighter work allows both worlds to recover, with faster recovery in the world that placed fewer extra orders. Late rain makes both worlds worse off and narrows the relative aid gap by **0.56 points** in this particular case. All lighter conditions in this experiment had clear harm within the model. Moving the links changed an average effect by at most **0.181 points** across the 18 conditions and never changed the verdict.

The benchmark reuses decision rules fit before the weather test. The late background and rain settings are held away from the checkpoint observations, and every method receives 293,888 shop updates per decision. It uses new worlds and the two held-out configurations. Intervals and error are checked against the full-run simulation reference.

| Method | Mean absolute error | Correct | Wrong | Unclear | Reference inside interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full runs | 0.175 pp | 376 | 0 | 56 | 391 / 432 |
| Random selection | 0.276 pp | 334 | 0 | 98 | 376 / 432 |
| Selection from shop states | 0.251 pp | 330 | 0 | 102 | 402 / 432 |
| Selection with links | 0.203 pp | 335 | 0 | 97 | 408 / 432 |

The link information helped relative to shop-only selection. Full runs still resolved more cases at the same budget. Interval coverage here is empirical on a finite simulation reference. Rain and available capacity are controlled inputs in this model, so the result establishes sensitivity to hidden **late workload**, leaving generalization to other models open.

## Reproduce

Run the following with Python and NumPy in this directory.

    python3 weather_study.py

The script writes **ELSEWHERE-weather.html** and **weather-results.json**. The JSON includes per-condition paired estimates and individual benchmark decisions. The original study command, **python3 study.py**, rebuilds the dry experiment.
