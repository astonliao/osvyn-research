# Revision Queue

**Osvyn Research** · v1.0.0 · Prioritizing label review across successive Kepler catalogs

**The model failed the subgroup requirement.** Given 140 review slots, it found 23 of 113 subsequent switches. The baseline selected on development data found two. But the model missed every one of the 18 switches from an earlier false-positive label. A team reading only the aggregate score could overlook an entire direction of revision.

### Reproduce

From this directory, with CPython 3.11.15 and no external packages, run the complete comparison offline.

```sh
python3.11 -I -B run.py
```

The output includes `passed: false`. This indicates failure of the scientific prediction. The tests and result reproduction should succeed. Use `python3.11 -I -B test.py` for artificial tie, split, leakage and missing-successor examples. For your own revision data, [model.py](model.py) exposes training, ranking and scoring functions.

### Decision and design

Which existing labels should a reviewer revisit? We predicted an **observable catalog change**. We did not decide which label was correct, find new planets or fit a light-curve classifier. Revisions can reflect different processing procedures.

1. Fit a categorical model on 1,757 Q1–16 records linked forward to DR24. There were 57 observed switches and 531 without a comparable successor.
2. Select using 610 separate records on that transition, with 25 switches and 191 unavailable successors. A smoothed frequency table using prior disposition, signal-to-noise band and period found five switches. The best simple baseline, prior disposition alone, found two.
3. Reserve different stars and a later transition, DR24 to DR25. Score the first tenth of each of 20 batches rounded down, totaling 140 reviews of 1,474 records. Only 113 were observed to switch and 81 had no comparable successor. Missing successors consume review slots and have unknown underlying status. Another 2,663 training and 891 development rows had ineligible starting labels. All held-out starting rows were eligible.

### Held-out result

| Ranking | Found of 113 | From candidate, of 95 | From false positive, of 18 |
| --- | ---: | ---: | ---: |
| Selected rate table | 23 | 23 | 0 |
| Rate table with impact | 13 | 11 | 2 |
| Long period, then weak signal | 10 | 6 | 4 |
| Categorical naive Bayes | 9 | 5 | 4 |
| Weakest signal | 7 | 2 | 5 |
| Selected prior-only baseline | 2 | 0 | 2 |

The selected model found switches in 16.43% of reviewed records, against 1.43% for the selected baseline. Recall increased by 18.58 percentage points (95% paired batch bootstrap interval 11.61–26.92). Recall from the earlier false-positive group fell by 11.11 points, beyond the predeclared 10-point limit. The rate table did review 56 records in this group. The problem was their order. The historical baseline spent all 140 slots there. On this later edition even the strongest simple rule in hindsight found only ten switches overall. See [all methods and uncertainties](results.json) and the [protocol](protocol.md).

**Follow-up after seeing the result.** Run `python3.11 -I -B followup.py`. Keeping the same 56 slots and using the weakest signals within the false-positive group recovered six switches while retaining the original 23 candidate switches. The corresponding development count in that group fell from three to two. This was chosen after inspection and requires a new untouched transition before adoption. It does not change the original failed result.

### Reuse and limitations

Each profile encodes earlier disposition (1 candidate, 0 false positive), binned signal-to-noise, period, duration, depth and impact, then the outcome (1 observed change, 0 unchanged, ? unavailable). Training rows are aggregated. Only the first six characters reach a ranker. [source.py](source.py) lists edges in archive units and reserves level 6 for missing measurements. The scorers do not model missingness mechanisms or represent a random sample of stars. The held-out split concerns these model choices. Other portfolio work also uses DR25 for a separate grouping question.

[Archive documentation](https://exoplanetarchive.ipac.caltech.edu/docs/Kepler_KOI_docs.html) · [Thompson et al.](https://doi.org/10.3847/1538-4365/aab4f9) · [Active label cleaning](https://www.nature.com/articles/s41467-022-28818-3) · [Osvyn label review](https://osvyn.net/solutions/label-review/)

We used the NASA Exoplanet Archive, operated by Caltech under NASA contract through the Exoplanet Exploration Program. Derived bins from q1_q16_koi, q1_q17_dr24_koi and q1_q17_dr25_koi, retrieved 2026-12-31. Optional online audit with curl is `python3.11 -I -B source.py | cmp - transitions.json`. Original code under MIT. Credit Osvyn Research, the release commit and the archive. No endorsement implied. Inspired by [@byswergiu](https://www.instagram.com/reel/DfkkR1ctJZ0/).
