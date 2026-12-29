# Do busy days look different at closing?

An observational check of the time window used to measure backlog. The public records contain no controlled staffing or rewiring experiment. They cannot tell us what would have happened on the same day with one more worker.

## Reproduce

C. Amaral, M. Fantinato and S. Peres, [Incident management process enriched event log](https://doi.org/10.24432/C57S4H), UCI Machine Learning Repository, CC BY 4.0 ([license](https://creativecommons.org/licenses/by/4.0/)). The CSV included here aggregates and transforms these data. Raw records are excluded.

With Python, pandas, NumPy and Matplotlib installed, run from this directory.

```sh
curl -fL 'https://archive.ics.uci.edu/static/public/498/incident+management+process+enriched+event+log.zip' -o incidents.zip
python3 incident_windows.py incidents.zip
```

The script verifies the archive hash, checks that dates agree across all event rows per ticket, then writes incident-windows.csv and paper/figures/incident-windows.pdf. All 450 comparisons are included. The 15 variants reuse the same dates.

## Design

Use the first twelve complete Monday–Friday weeks in March–May 2016, the three months with dense opening records. The start date is March 7. Pair the same weekdays in weeks 1 and 2, 3 and 4, and so on through May 27. No day repeats within an analysis. Tickets can span multiple dates. Mondays and holidays are retained. There is no claim of randomization, independent samples or preregistration.

Each ticket counts as one from opening to recorded resolution, excluding the resolution instant. Intersect that interval with the eight-hour window and divide total ticket-minutes by 480 to get average backlog. Compare with the count exactly at the end. Differences are second day minus first day. Opposite signs indicate disagreement. Zero is a tie. The optional opposite_5 column requires absolute differences of at least five tickets on both measures. This is a sensitivity check without a business threshold. The log records time to the minute. We used its clock as recorded. Actual staffing hours are unknown.

| Ticket definition | Cases | 08–16 | 09–17 | 10–18 |
|---|---:|---:|---:|---:|
| Opening to resolution | 23,362 | 0 | 2 | 2 |
| Exclude reopened cases | 23,088 | 0 | 2 | 2 |
| Formal closure, same cases | 23,362 | 1 | 1 | 0 |
| Formal closure, all cases | 24,918 | 0 | 0 | 0 |
| Resolution, new arrivals within window only | 23,362 eligible | 3 | 5 | 5 |

Counts are disagreements out of 30 comparisons each. Only the new-arrivals 08–16 comparison includes a tie. New arrivals omit all carryover and arrivals exactly at the endpoint. The primary analysis includes carryover, so missing history before the log begins can bias early counts. The first week of records precedes the first comparison. Missing resolution times may also be systematic. Ticket counts include waiting and do not measure labor hours or remaining effort.

On April 27 versus April 20 the mean increased by 23.66 tickets while the endpoint fell by 11. On May 27 versus May 20 the mean fell by 34.51 while the endpoint rose by 17. In 28 of 30 comparisons the signs agreed. This is a reason to report the outcome window explicitly, with no inference about the effect of staffing.
