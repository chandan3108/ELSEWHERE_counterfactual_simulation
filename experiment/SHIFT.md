# One extra worker

Open **PLAY-ELSEWHERE.html**. The game shows one shift in the same print-shop district twice. The shops on the left have their usual staff. Shop 01 on the right has an extra worker.

Click **Open the shops** and follow the blue parcels. Each parcel is a printing job the receiving shop has agreed to take on. The parcels become work for that shop when the jobs come due. A shop falls behind when the work it needs to finish exceeds the staff time it has. Orange signals can show pressure from shops that already fell behind.

At the deadline you can send the extra worker home or keep them on. At closing, compare how many shops are behind. **Try the other ending** to replay the same shift from the very same early history.

## What this has to do with the research

ELSEWHERE uses paired simulations to compare what happens under different decisions in the same situation. The question is how much we can infer about the later effect of a decision from the early part of the simulation, and when we need to run more of it.

This playable shift is a selected example from the matched reference in the budget study. The early comparison has 15 shops behind with usual staff and 10 with extra help. At closing, 11 shops are behind on the usual shift, 13 if the worker leaves, and 10 if the worker stays. Across 16,384 matched pairs, the signs agree with the example. [See the experiment and budget results](BUDGET.md).

The display uses recorded orders, workloads, and overloads from the model. It plays the outcome for the selected staffing decision. The print shop and work units are illustrative.

## Reproduce the playable file

From this directory, run with Python and NumPy.

    python3 shift_demo.py

This builds the offline HTML file from the study code, the existing budget results, and the included print shop artwork. The other experiment pages continue to expose the data and controls for their respective tests.
