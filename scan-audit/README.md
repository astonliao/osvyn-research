# Scan Audit

**Osvyn Research** · v1.0.0 · An evaluation discrepancy in a public example

**The planned comparison failed its reference check.** With a 10 mm fallback for missing diameters, we counted 543,159 false marks. The example report lists 548,420. The difference of 5,261 is fully accounted for by changing how excluded findings with diameter −1 are handled. This is an audit of one mirrored scoring example. It supplies no evidence of diagnostic ability or error in any clinical system.

### Reproduce

From this directory with CPython 3.11.15 and no external packages, run the count audit and exploratory comparison offline.

```sh
python3.11 -I -B run.py
```

Expect `primary_accepted` to be **false**. [counts.json](counts.json) contains aggregate counts and anonymized per-scan score ranks. The command checks the supplied count against the target, computes seven operating points on the control, checks them against a second calculation and resamples scans. To reconstruct all counts from scratch, including the discrepancy itself, run `python3.11 -I -B source.py | cmp - counts.json` with curl and network access. The converter downloads pinned research files to a temporary folder and checks their digests. No images are needed. If an upstream service is unavailable, the offline comparison still runs.

### What failed

The two evaluator copies we examined substitute 10 mm for missing diameter. A mark 2 mm away is excluded under that rule. Directly squaring half of −1 produces a 0.5 mm effective radius, so that same mark is counted. On this example, direct squaring recovers the report total. Ignoring every unknown-size exclusion gives 548,755. This is **not evidence of which code generated the report**. See [original protocol](protocol.md), [discrepancy investigation](discrepancy.md), [public example output](https://huggingface.co/Lien-Feng/Lightweight-2-5D-LUNA16/blob/c3f98a1ff1410781aaddf8b07773e2a34dc02cd2/official_assets/evaluationScript/exampleFiles/evaluation/CADAnalysis.txt), [evaluator copy A](https://github.com/uci-cbcl/DeepLung/blob/caa79ca248e0684bd2b2df844c868eb772cf5012/evaluationScript/noduleCADEvaluationLUNA16.py) and [copy B](https://github.com/gzuidhof/luna16/blob/adc76fdc580807742fee4c6453c728a2d6d76ed3/src/evaluation/noduleCADEvaluationLUNA16.py).

### Exploratory denominator test

Only the direct-square control matched all five aggregate checks. On that control, 888 scans contributed 551,065 marks and 1,186 target nodules, of which 1,120 had a match at any confidence. Only 601 scans had a reference nodule. Mistaking 601 for the denominator changes the acceptable false mark count even if all predictions are retained.

| False positives per scan | Sensitivity using 888 | Sensitivity using 601 | Difference in percentage points, paired 95% interval |
| ---: | ---: | ---: | ---: |
| 0.125 | 0% | 0% | 0 [0, 0.084] |
| 0.25 | 0.084% | 0.084% | 0 [0, 0] |
| 0.5 | 0.084% | 0.084% | 0 [0, 0.083] |
| 1 | 0.169% | 0.169% | 0 [0, 0] |
| 2 | 0.422% | 0.253% | 0.169 [0, 0.426] |
| 4 | 0.759% | 0.506% | 0.253 [0, 0.589] |
| 8 | 1.602% | 1.012% | 0.590 [0.179, 1.025] |

We kept tied scores together and used attainable thresholds without interpolation. These are sample submission values, unsuitable for a leaderboard or medical comparison. The 1,000 paired bootstrap draws resample scans, with no patient-level generalization claim. We keep the high-score tail and verify its coverage at every budget in every draw. Each anonymous profile contains a reference count and ordered bins of matching and false marks. No identifiers or coordinates are included.

For other evaluations, pass your expected scan IDs and independently recorded processing outcomes to `inventory` in [froc.py](froc.py). A zero-mark scan requires a successful processing record. Duplicated, missing and failed scans invalidate the run. `curve` accepts cumulative false counts and incremental hits per tied score. Run `python3.11 -I -B test.py` for the missing-scan and tie examples.

### Credit and terms

Original code under MIT. Derived counts adapted from Bram van Ginneken and Colin Jacobs, [LUNA16 Part 1/2 v3](https://doi.org/10.5281/zenodo.3723295) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), retrieved from [the pinned mirror](https://huggingface.co/Lien-Feng/Lightweight-2-5D-LUNA16/tree/c3f98a1ff1410781aaddf8b07773e2a34dc02cd2/official_assets/evaluationScript). See [the data terms](https://luna16.grand-challenge.org/Data/), [Setio et al.](https://doi.org/10.1016/j.media.2017.06.015), [LIDC/IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/) and [Armato et al.](https://doi.org/10.1118/1.3528204). We acknowledge the National Cancer Institute and the Foundation for the National Institutes of Health for their critical contributions to the public LIDC/IDRI collection. No endorsement implied. Credit Osvyn Research, the upstream sources and the release commit. Inspired by [@byswergiu](https://www.instagram.com/reel/DhldllHJ4eJ/).
