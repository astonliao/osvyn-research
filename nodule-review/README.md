# Which CT candidate filter survives missing scans?

Osvyn Research · Benchmark methods for deidentified data. Research use only. No clinical use.

A research team comparing two filters has to decide whether the lead depends on a handful of records. We changed **where a filter reads the CT**, keeping the data, feature budget and tree budget fixed. On 178 unseen scans the spherical filter found **125 of 247 reference nodules**, compared with **108** for the selected three-plane filter. Both produced exactly 178 false marks. The spherical filter missed 122 references, including 12 found by the other method.

A second question arose after scoring. How many scans would have to disappear to erase the lead? We built an [exact search](robustness.md) that removes the same records for both filters and recalculates both cutoffs. **Any 11 deletions leave a lead. Twelve can produce a tie.** Even a scan with no reference nodules can change which model wins.

[Open the offline comparison after downloading](inspect.html) · [Primary protocol](protocol.md) · [Test results](test.json) · [Retrospective audit](diagnosis.json) · [Reproduction and sources](sources.md)

## Try the tools without CT data

Run from this directory after [installing NumPy](sources.md). Both examples are synthetic. No data is sent anywhere.

```sh
python -B stress.py stress-example.json --limit 1
python -B export.py example.json
```

In the [four-scan example](stress-example.json), the first method leads 3 to 1. Deleting the only scan with no reference nodules makes the second method win 4 to 3. That scan carried five high false scores. A reviewer counting only reference nodules would miss this risk.

For your own already matched and capped observations, use one JSON row per independent scan and two objects in the same order on each row. The `best` list has one highest score per reference, including `null` for missed findings. Use the same references in each object. The `false` list has every retained false score, omitting ignored marks. Higher scores rank first. Keep all scans, including empty ones. Verify scan and reference identity upstream. The tool checks lengths but cannot establish identity. Do not use it on multiple rows from one patient. Start with small removal limits because exact search cost grows with the number of distinct scores, the false counts and the requested limit.

- `lead.minimum` gives the smallest remaining first minus second hit count among all removals of that size. A zero permits a tie.
- `target.minimum` minimizes 100 times that gap minus 3 times the remaining reference count. A negative value breaks a three-percentage-point requirement. Examples for the two tests may differ. The search stops at the first simultaneous failure or the requested limit.
- The [rank exporter](export.md) takes lists of candidate scores by scan. The first example row ends in ranks 2 and 0. Rounded first, 0.411 and 0.4109 both become 0.41 and lose the last available slot. In full precision only the lower score is removed. Zero denotes a removed mark. Share only the order when that is all an evaluator needs. Ranks cannot reconstruct a calibrated probability.

## Matched experiment

We used four complete LUNA16 subsets, 356 distinct volumes and 356 patient codes. Training used 146 scans and 119,714 candidates with 256 positives. Development used 32 scans, 30,433 candidates and 47 references. The two reserved subsets contributed 178 scans and 150,408 candidates. Their images and outcomes never entered fitting or model selection. Candidate class, patient key, coordinates and acquisition order were excluded from learned features. World coordinates locate each sample in the volume.

The [three designs](design.md) each read 145 intensities per candidate, summarize 37 values and train three histogram-boosted tree models at fixed seeds. One samples a plane, one samples three orthogonal planes and one spreads directions over a sphere. Each seed gets 96 depth-four stages with identical choices of feature subsets. The number of actual splits may vary. Development chose 96 stages for all three. Mean sensitivity on the seven budgets selected three planes over axial as the primary control. These are inexpensive candidate filters. The study does not compare with the strongest full 3D neural detectors.

| False marks allowed per scan | Actual false marks per arm | Axial hits | Three planes | Sphere | Gain in percentage points vs three planes |
|---:|---:|---:|---:|---:|---:|
| ⅛ | 22 | 37 | 66 | 82 | 6.48 |
| ¼ | 44 | 45 | 75 | 94 | 7.69 |
| ½ | 89 | 57 | 85 | 112 | 10.93 |
| 1 | 178 | 69 | 108 | 125 | 6.88 |
| 2 | 356 | 84 | 122 | 144 | 8.91 |
| 4 | 712 | 107 | 143 | 161 | 7.29 |
| 8 | 1,424 | 131 | 157 | 177 | 8.10 |

The primary difference was **+6.88 percentage points** with a paired 95% percentile interval of **+1.59 to +11.98**. The predeclared criterion required a point estimate of at least three points and a lower limit above zero. It passed. The data remain compatible with a true gain below three points. The average gain across the seven budgets was 8.04 points [4.66, 11.35]. Individual seed differences at the primary budget were 8.10, 9.31 and 6.88 points. Uncertainty comes from 5,000 whole-patient resamples with cutoffs reselected in every draw, conditional on fixed models. Secondary intervals are descriptive.

The smallest diameter-group gain was one extra hit among 64 references at least 10 mm across. The lowest spherical sensitivity by size was 45/106 below 6 mm, vs 36/106. The middle group had 39/77 vs 32/77. Subset 2 had 74/128 vs 62/128 and subset 3 had 51/119 vs 46/119. The pooled threshold moved false marks between scans. On 52 scans the spherical model produced more, by as many as five, and on 54 it produced fewer.

## Where the comparison fails

**Ranking.** The supplied candidates reached 243 of the 247 references. The strict per-scan cap left 219 reachable for sphere. At the primary operating point, sphere gained 29 hits and lost 12. All 12 were below the scoring cutoff despite surviving the cap. Allowing twice as many false marks recovered six of those 12. An exploratory average of the two models recovered eight, lost four other sphere hits and ended at 131. This costs both sets of features and models, and uses an already inspected test set. It needs its own untouched comparison.

**Removal.** After any six removals the three-point effect-size threshold still holds. One seven-scan deletion gives 117 vs 111 among 233 references. A twelve-scan deletion gives 103 vs 103 among 212. These are deliberately adverse choices. They do not estimate how likely missing data are. [The proof and procedure](robustness.md) include explicit threshold ties, witness replay and exhaustive small tests. The primary comparison always includes all 178 scans.

**Serialization.** Rounding to two decimals changed the selected comparator by up to 1.62 points and left the primary difference unchanged, below our materiality criterion. Sphere went from 125 to 124 hits, with 173 false marks. Rounding after the strict cap also gave 124. Ties at the global threshold alone suffice to explain the loss. At one decimal and an eighth of a false mark per scan, sphere fell from 82 to 58 hits. The [complete audit](encoding.json) reports every precision, alternative diameter convention, and comparison before and after the cap.

For sphere, exact ranks stored in a 16-bit unsigned field took 300,816 bytes vs 1,203,264 for double precision, with unchanged mark positions. Their compressed score arrays took 60,260 and 1,136,946 bytes respectively using zlib level 9. Half precision took the same uncompressed size as ranks and changed one selected mark across the seven comparisons. A second scoring implementation used scalar spatial matching and counted all false scores at or above each reference score. It agreed on every paired draw for ranks and full precision in all three arms. A smaller, label-dependent partition preserves the seven current prefixes only. These numbers concern numerical arrays and exclude coordinates, storage wrappers and transport.

Use the method to audit an evaluation pipeline. The test budgets choose points on a held-out curve. They supply no prospective operating threshold, evidence for use on another population, or comparison with ten-fold challenge scores.
