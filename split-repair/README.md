# Split Repair

**Osvyn Research** · Evaluation tooling · v1.0.0 · [Why independent recordings matter](https://osvyn.net/solutions/evaluation-splits/)

When two clips from one recording land on opposite sides of a draft split, how many rows have to move? This program keeps whole sources together and preserves the exact test row count. Use it **before** any training, tuning or test access. If a model already saw those examples, collect an independent evaluation set.

### Try it

Use CPython 3.11.15. No packages or network required. From this directory run the frozen comparison with one command.

```sh
python3.11 -I -B run.py
```

To repair the five-row example, run `python3.11 -I -B repair.py < example.csv`. Clip 2 joins clip 1 in training and clip 4 moves to test. Both rows of cam1 now stay together and test still has two rows. On your own machine replace the file with UTF-8 CSV headed `id,source,split`, one unique ID per row, a stable group label and train or test. The result is CSV on stdout. Keep identifiers private. Treat untrusted CSV as data in a text parser. A nonzero exit indicates failure, including an impossible target or excessive job size. Save to a separate file. Do not overwrite the input with shell redirection.

### What changed

7,198 held-out KOIs from 6,185 Kepler targets, grouped into 24 blocks with five simulated drafts each. Every draft crossed a star. All four methods produced zero overlap while preserving size and rows in all 120 trials. Totals count moves across repeated trials.

| Method | Rows moved | Mean moves saved by exact repair per trial, paired 95% interval |
| --- | ---: | ---: |
| Fresh size-matched group shuffle | 11,656 | 84.52 [82.78, 86.12] |
| Majority then singleton fill | 2,648 | 9.45 [8.47, 10.42] |
| Tie-aware greedy | 1,522 | 0.067 [0, 0.183] |
| Exact repair | 1,514 | Reference |

Exact repair moved 87.0% fewer rows than reshuffling. It tied the best heuristic in 116 cases and saved eight moves in four. The interval includes zero, so these data do not establish a typical advantage over that heuristic. Use exact repair when an optimum or a clear infeasibility error matters. Absolute shift in candidate share averaged 1.44 percentage points vs 8.37 for reshuffling and reached 5.36 for exact repair. Monitor balance separately. No planet detection, accuracy or real deployment gain is measured.

### How it works

For each repeated source with n rows, t originally in test, sending it to train costs t moves. Sending it to test costs n−t. For each prefix and attainable test size keep the cheapest assignment. Future cost depends only on that size. Singletons fill any residual size r with exactly |r−original singleton test count| moves. This proves optimality under one source key and one row-count constraint. Ties use a stable source order. One source split across two rows with target one is impossible. The 500,000 transition guard can also reject a feasible large job. Combine related identifiers into components upstream. This does not infer aliases, enforce time boundaries or balance classes.

Run `python3.11 -I -B test.py` for the exhaustive small-instance oracle and validation checks. During development the oracle found an unnecessary rejection of all-train or all-test drafts. Those now pass unchanged. Such drafts have no evaluation value by themselves.

### Provenance

[Protocol and uncertainty](protocol.md) · [machine-readable results](results.json) · [DataSAIL](https://www.nature.com/articles/s41467-025-58606-8) · [GroupShuffleSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html)

[Thompson et al. 2018](https://arxiv.org/abs/1710.06758), [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/docs/Kepler_KOI_docs.html) Q1–Q17 DR25, retrieved 2026-12-31. We acknowledge the NASA Exoplanet Archive, operated by Caltech under NASA contract through the Exoplanet Exploration Program. Only derived frequencies of anonymous host profiles are included. Each digit denotes one candidate (1) or false-positive (0) catalog disposition. These are catalog decisions. A 1 does not establish a confirmed planet. The input order is synthetic. Optional source audit requires curl and network access. Run `python3.11 -I source.py | cmp - profiles.json` to check for upstream changes.

Original code under MIT. No endorsement or rights to third-party materials implied. Cite Osvyn and this version's commit alongside the data source. Credit to @byswergiu for the [Kepler project prompt](https://www.instagram.com/reel/DfkkR1ctJZ0/).
