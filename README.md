# ELSEWHERE

[**Same Help, Opposite Outcomes: Late Spillovers and Early Simulation Limits in Multi-Agent Systems**](ELSEWHERE-paper.pdf)

Chandan N. · Department of Computer Science and Engineering (Artificial Intelligence and Machine Learning), PES University, Bengaluru, India

**[Play Night Shift](https://chandan3108.github.io/ELSEWHERE_counterfactual_simulation/experiment/PLAY-PARTNERS.html)** · [One-page overview](ELSEWHERE-brief.pdf) · [Code and data guide](experiment/README.md)

**How soon can you tell whether an extra worker helped?**

I started with a train simulation. I could replay the same trip after changing one decision, but I wanted to know how much of the trip I really had to simulate. Could I stop halfway if one choice already looked better?

I switched to print shops because they let me track something that a halfway score misses. When a shop catches up, it can promise to do more work later.

## One shift, two endings

In the replay, the extra worker cuts the number of shops behind from ten to six on both maps. The shops also accept 17 orders instead of 14. After the deadline, each shop keeps the same number of connections, but some of its partners change.

![At closing, the worker changes the number of shops behind from 9 to 11 on the left and from 10 to 8 on the right.](experiment/paper/figures/partner-replay-closing.png)

I picked this shift to illustrate the question. The paper reports what happened across repeated runs.

## What held up

- **Bookings mattered.** When I made both staffing choices accept the same orders, the extra worker could no longer make any shop worse off under the model's rules.
- **Closing time gave an incomplete picture.** In one queue experiment, the worker helped on one map and hurt on the other in 31 of 36 map pairs at closing. Using average backlog over the late shift, that happened in none of the 36.
- **The changes were small on real handoff networks.** I used recorded IT ticket volumes and routes to simulate staffing changes. Ten of 752 comparisons based on recorded exchanges changed sign. All ten involved the same sender in March. None cleared the study's practical threshold on both maps.
- **Finishing the runs worked best.** At all four computing budgets, running a smaller sample to completion settled more decisions correctly than starting more runs and choosing which ones to finish.

## Try the replay

[Play the partner swap](https://chandan3108.github.io/ELSEWHERE_counterfactual_simulation/experiment/PLAY-PARTNERS.html) in your browser. No download or account needed.

Press **Open the shops**. At step 8, guess whether the worker will still help at closing. Press **Watch the ending** and compare the two staffing counts **within each map**. Fewer shops behind is better. Restart repeats the same shift.

[Try the second replay](https://chandan3108.github.io/ELSEWHERE_counterfactual_simulation/experiment/PLAY-NETWORKS.html) to see what happens when the number of connections changes.

## Find your way around

| Path | Contents |
| --- | --- |
| [ELSEWHERE-paper.pdf](ELSEWHERE-paper.pdf) | Full working paper, including the methods, figures, limitations and references. |
| [ELSEWHERE-brief.pdf](ELSEWHERE-brief.pdf) | A one-page account of the question and results. |
| [experiment/](experiment/README.md) | Replays, simulation code, saved results and a guide to each experiment. |
| [experiment/paper/](experiment/paper/) | LaTeX sources, bibliography and figure builder. |
| [experiment/paper/figures/](experiment/paper/figures/) | The figures and replay captures used in the paper. |
| [requirements.txt](requirements.txt) | Python packages for analysis and plotting. |
| [index.html](index.html) and `.nojekyll` | Open the demo at the site root and serve the files directly on GitHub Pages. |
| [.gitignore](.gitignore) | Keeps local builds, caches and raw downloads out of Git. |

## Check the results

From the repository root, use Python 3 in a virtual environment.

```sh
python3 -m pip install -r requirements.txt
cd experiment
python3 verify_results.py
python3 handoff_check.py
python3 observed_verify.py
```

These checks use the included results and team summaries. The [experiment guide](experiment/README.md) covers full simulation runs, source data and rebuilding the PDFs.

The [UCI incident log](https://doi.org/10.24432/C57S4H) supplied the handoffs and ticket counts. A [textile scheduling dataset](https://doi.org/10.5281/zenodo.15487235) supplied a second distribution of order sizes. Both datasets are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The staffing decisions and their effects are simulated.
