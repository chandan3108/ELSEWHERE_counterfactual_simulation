# ELSEWHERE fatigue experiment

Open **ELSEWHERE-fatigue.html** in a browser. Use **Find first refusal** on the default replay. The purple dashed route marks a shop turning down an order it had capacity to accept. The inspector shows its fatigue at that decision. Toggle the rule to replay the same request.

## Model

Fatigue is a synthetic score between 0 and 1. It gains 0.25 after each overloaded step and loses 0.125 after each manageable step. A shop with capacity to take an order can decline it with probability 0.65 times its current fatigue. The order and refusal random draws are matched across the aid and no-aid boards and the rule settings.

The fatigue rule changes which commitments are accepted before the deadline. In this model, those promises add workload from step 8 onward. The early loads, capacities, and overload states are identical when the rule is switched on or off. We check this directly, as well as a case where a recovered shop turns down new work. The default replay was chosen from six fixed seeds because it contains a refusal.

The primary comparison uses the ring network, near links, one deadline, and lighter late work. The grid also tests standard late work, a staggered deadline, a mesh network, and the farther link layout. There are 8,192 paired worlds per condition. The late effect is the final overload share with aid minus the one without aid. Each outlook uses the half-percentage-point decision margin from the earlier experiments.

## What the test found

| Primary ring case | Orders accepted without aid | Orders accepted with aid | Late effect of aid |
| --- | ---: | ---: | ---: |
| Fatigue off | 9.34 | 11.46 | +4.55 pp |
| Fatigue on | 9.08 | 11.09 | +4.33 pp |

With lighter late work, the paired fatigue rule reduced the late aid gap by **0.22 percentage points** in the primary case. Its approximate 95% Monte Carlo interval was **−0.29 to −0.15 percentage points**. The rule reduced commitments on both boards and the final verdict remained harm. Across the grid, fatigue never changed the verdict and shifted the late effect by at most **0.26 percentage points**.

In the fixed-budget test, the same learned decision rules from the earlier experiment see the observed commitments and workloads. Link-aware selection also sees the planned connections. Each method has 293,888 shop updates per decision. The test pools 18 repeated decisions per condition from 16 held-out layout conditions, including fatigue on and off.

| Method | Mean absolute error | Correct | Wrong | Unclear | Reference inside interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full runs | 0.167 pp | 250 | 0 | 38 | 271 / 288 |
| Random selection | 0.249 pp | 230 | 0 | 58 | 271 / 288 |
| Selection from shop states | 0.264 pp | 229 | 0 | 59 | 268 / 288 |
| Selection with links | 0.233 pp | 215 | 0 | 73 | 266 / 288 |

Links reduced the mean estimation error relative to shop-state selection and increased the number of unclear decisions. Full runs remained the strongest comparator by error and correct verdicts. These are measurements within this synthetic network.

## Reproduce

Run the following with Python and NumPy in this directory.

    python3 fatigue_study.py

This generates **ELSEWHERE-fatigue.html** and **fatigue-results.json**. The existing dry and weather study commands use the shared presentation template.
