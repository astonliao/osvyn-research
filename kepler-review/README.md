# When a test event is new but its star is familiar

**Osvyn Research · Kepler review 1.1** · [Study protocol](protocol.md) · [Full numerical results](reference.json) · [Source files and hashes](sources.json)

An event-level duplicate check found **zero** shared event IDs between the archived training and test files. Grouping by source found **851 of 1,499 test stars** in training. These are different signals from the same stars. The original benchmark can ask about another event at a known star. An evaluation for previously unseen stars needs a different split.

We built a loader, trained three two-view networks on actual folded Kepler light curves, tested a review policy and compared models with and without related events. **The proposed policy failed.** A simple empirical threshold sent 165 fewer stars for review and left 16 fewer wrong automatic decisions on this test. We would keep the split check and decline to deploy the proposed policy.

## Which part can I use?

**For a team building evaluation splits.** The source checker reads [Osvyn’s public split example](https://osvyn.net/edition/solutions/files/evaluation-split.csv) directly. Save that CSV and run `python3 -B lineage.py evaluation-split.csv --hold-out-site`. The original worked example has four items, three sources and no overlap. Moving its renamed crop into the test partition is detected even when all example IDs differ. This is a controlled check of file compatibility. It is not a production integration.

For a new file, use columns `site,recording_id,example_id,parent_recording_id,partition`. Use globally unique recording keys, list a root as its own parent, and supply train, validation or test as the partition. The checker follows ancestry, rejects cycles and ambiguous parents, and exits nonzero when a source crosses partitions. The site option additionally checks whether a test site occurs anywhere else. It cannot discover undocumented links. The same operation on actual Kepler events is `.venv/bin/python -B lineage.py stars.csv --export-kepler replay/curves` after reproduction. This exports an original-split manifest and exits 1 because of shared stars. The same telescope is intentional.

**For a dataset team.** Check the source inventory and generate a review queue from binary model scores. One review covers the whole original source, such as a star with several events or a recording with several clips. Only the astronomy application was evaluated. This utility needs the Python standard library. Run the synthetic interface check with `python3 -B example.py`. It should block a different event from a training source, then route two new groups, one for review.

For your own application, use a training source list with header `group`, a labeled calibration CSV with `group,event,score,label` and an unlabeled incoming CSV with `group,event,score`. Provide one event per row, scores from 0 to 1 and binary reference labels. A group needs the same stable identifier across files. Use letters or digits first, then letters, digits, dots, underscores or hyphens, up to 96 characters. Keep source coverage complete. The check cannot detect aliases, omitted groups or training done before regrouping. An output file must be new.

```sh
python3 -B route.py train.csv calibration.csv incoming.csv queue.csv
```

This runs the **experimental** policy. It refuses shared sources and repeated event keys. It prints every risk test. An empty cutoff sends the entire action to review. An automatic route means the simulated policy would skip a second check. No external actions are performed. Labels, group integrity and the stability of the population still need independent review.

**For an independent score check.** In a clean Python 3.9.6 environment with curl, install just NumPy 2.0.2. Run `python3 -B scores.py` in a fresh directory containing this release. This reads the ten original files from the publisher, independently recomputes ROC AUC, average precision, Brier score, calibration decisions, group counts, false promotions, missed candidates and the main development comparison from our saved scores. Open `scores/report.html` for the case viewer. The saved [network outputs](outputs.json) contain only little-endian float32 scores in base64, in source order by seed. Calibration scores exclude test stars. The exposed controls use the affected subset. No original labels or observations are copied into that file. The check validates scoring conditional on the outputs. Training, paired resampling and the diagnosis require the full path below. The secondary comparison is separately checked with `python3 -B labels.py scores`.

**For a researcher.** A clean replay trains from the original public observations and generates an offline case viewer. We tested CPython 3.9.6 on Apple Silicon with CPU-only execution, curl, the [exact package versions](requirements.txt) and single-threaded math. Use an isolated environment. These commands assume a fresh checkout in this directory and an unused output path. The original ten files total about 138 MiB. Package downloads are additional.

```sh
python3.9 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B run.py
```

The last command is the full reproduction command. It runs tests, downloads and hashes every shard, checks splits, trains, locks the primary calibration and model hashes, evaluates, fits controls, checks the CSV path, builds the case viewer and runs a separately identified follow-up. It requires exact agreement with the reference, including negative outcomes. A changed file, inaccessible Drive URL, different floating-point kernel or other mismatch may fail reproduction. Inspect the saved JSON before drawing conclusions. Do not relax checks to recover a score. Use `--directory another-run` for another run. The only existing entry allowed there is `curves`, an input cache. The loader verifies each original file by SHA-256 before use. All model weights and predictions are generated again. Run `.venv/bin/python -B check_intervention.py replay` to audit the follow-up from the saved predictions and original files, including a separate source partition check and scalar checks of both calibration gradients. Run `.venv/bin/python -B activation.py replay` to verify the inactive units against the original model weights.

To inspect identifiers alone after installing dependencies, run `.venv/bin/python -B check_split.py data-cache`. This downloads the same upstream files and intentionally exits with a source-overlap warning for this partition. The two numbers for each pair are overlapping source count and affected events in the second partition.

Open `replay/report.html` to switch between seven disagreements, inspect both flux views and compare individual networks. The report, weights and queue stay local. `replay/queue.csv` lists each event, its score, the star action, range across networks and routing choices. `replay/fit` includes unrounded scores, every threshold test, histories and times. `.venv/bin/python -B audit.py replay` replays the original split refusal and verifies all clean routes. Replay the queue from saved weights with `.venv/bin/python -B review.py new-queue.csv`.

For a new, research-only batch, add `--input batch.jsonl`. Each line must have exactly four fields. Supply a positive integer `kepid`, positive integer `tce_plnt_num`, and finite `global_view` and `local_view` arrays of 2,001 and 201 bins respectively with the upstream normalization. Include every event for each source. Known hosts are refused in this mode. This expects phase-folded views, not FITS files. It cannot verify preprocessing equivalence. Scores are estimates of label agreement, unsuitable for confirming planets.

## What happened

The source was Google's [AstroNet DR24 release](https://github.com/google-research/exoplanet-ml/blob/master/exoplanet-ml/astronet/README.md). We audited its published files, without assuming they reconstruct every historical experiment. A separate Protobuf reader checked identifiers against the study loader. After initial timeouts, an independent [NASA archive TAP query](https://exoplanetarchive.ipac.caltech.edu/docs/TAP/usingTAP.html) selected the three labeled classes from the original DR24 table. All 15,737 keys and labels agreed. All periods matched with absolute tolerance 0.00001 day or relative tolerance 0.00001, whichever is larger. That verifies the archived labeling task. It does not validate stellar physics or independently reconstruct the photometry. Section 3.1 of the [original study](https://arxiv.org/pdf/1712.05044) itself describes label errors. Run `.venv/bin/python -B catalog.py replay/curves` for this optional check. It uses the live archive, which can change.

| Partition | Original events | Retained events | Retained stars |
| --- | ---: | ---: | ---: |
| Training | 12,589 | 10,305 | 7,024 |
| Calibration | 1,574 | 1,421 | 1,342 |
| Test | 1,574 | 1,574 | 1,499 |

We kept the test population fixed. We removed its stars from calibration and removed both reserved sets from training. The final partitions share no stars or identical input representations. The archived test had 884 events whose stars also occur in training. Unknown labels in the filtered inputs numbered zero. The models receive just the two views. Neither the archive classifier nor fitted orbital metadata enters the networks.

Each network has 51,089 parameters. We pooled the global view to 401 bins and kept the 201-bin transit window. The ensemble averages three seeds and both time directions. Initial training took 55.2, 52.0 and 53.5 seconds per seed and test inference took 3.1 seconds on the study machine. Timings include local load variation. See the protocol for budgets. Performance refers to a static catalog, with no operational sampling clock.

| Event metric | Seed 19 | Seed 47 | Seed 83 | Ensemble |
| --- | ---: | ---: | ---: | ---: |
| Accuracy | .9454 | .9485 | .9479 | .9485 |
| ROC AUC | .9832 | .9860 | .9846 | .9860 |
| Average precision | .9321 | .9374 | .9267 | .9406 |
| Brier score, lower is better | .0573 | .0529 | .0550 | .0545 |

The ensemble missed 43 of 360 candidates. It promoted 37 of 970 astrophysical false positives and 1 of 244 non-transiting phenomena. Accuracy hides the 11.9% miss rate among candidates. A center-dip heuristic scored .7829 ROC AUC. This heuristic is a sanity check. All five policies below use the same trained ensemble.

| Review policy | Review slots | Stars auto-routed | Missed candidates left | False promotions left |
| --- | ---: | ---: | ---: | ---: |
| Separate cuts with Holm correction | 348 | 1,151 | 42 | 0 |
| Shared cutoff with Holm correction | 348 | 1,151 | 42 | 0 |
| Separate cuts with Bonferroni correction | 348 | 1,151 | 42 | 0 |
| Pooled empirical error at most 5% on calibration | 183 | 1,316 | 18 | 8 |
| Fixed 95% confidence | 578 | 921 | 1 | 0 |

The proposed policy gained **zero** automatic coverage over both matched controls. The paired 95% interval was [0, 0] percentage points. Against the empirical rule it lost 11.01 points [−13.14, −8.81]. Residual error for the proposed automatic queue was 42/1,151, or 3.65% [2.71%, 4.90%]. That queue contained only negative decisions. The empirical policy had no separate risk guarantee. It left 8 errors among 223 automatically handled candidate-bearing stars, 3.59% [1.83%, 6.92%]. Reviews are simulated allocations. No correction by a real expert is assumed.

**Why the policy failed.** Among 340 candidate-bearing calibration stars there were 55 wrong decisions. At a 0.65 cutoff there were 18 errors in 193 stars. At 0.75 no stars remained. None of the cuts passed the candidate-bearing risk test. Even the most confident positive reached only 0.65146. On the locked test, row 1,159 (zero-based) was a candidate at 0.03876, missed by the proposed rule. A real error in the other direction was row 295, an astrophysical false positive at the maximum score. See the viewer for the actual signals. These labels do not establish physical truth.

**Does exposure move the score?** In a separate, deliberately exposed development control, we exchanged 1,081 of 10,305 events, keeping counts by label and steps identical. Among the affected 815 calibration events from 773 stars, mean per-star accuracy was 97.61% in both arms. Difference 0.00 points [−0.52, +0.52]. Per-star Brier score changed from .02984 to .02230, difference −.00755 [−.00986, −.00514]. In one seed this difference reversed. Exchanging training data changes more than exposure alone. These are conditional paired intervals for these fitted networks. There is no evidence here that a published paper overstated its accuracy.

## Diagnosis and a separate test

All 208 events tied at the ensemble maximum had every last hidden unit inactive in both orientations across the three networks. Their output depended only on the final biases. That tied set contained 201 candidates and 7 astrophysical false positives. No monotone rescaling of the same scores can separate those cases. See the [follow-up design](followup.md). This diagnosis was made after inspecting results.

**Why did the tie disappear without the intervention?** On a new internal split, the original network trained with seed 19 produced a distinct probability for every event. Seeds 47 and 83 assigned their respective maximum to 317 and 374 events. Average just those two models and **303 of 2,051 events share the maximum**. Average all three and every score is different. Looking only at the average would miss both individual failures. This leave-one-out check is exploratory. Tied model outputs alone cannot establish which units were inactive.

You can check the original test with **no packages or downloads** after checkout. Run `python3 -I -B plateau.py`. The three networks assign their maximum to 239, 224 and 241 events respectively. Exactly 208 reach all three maxima. Run `python3 -B test_plateau.py` to check six cases including ties caused by cancellation. To check your own ensemble, run `python3 -I -B plateau.py --csv predictions.csv`. Supply 2 to 32 distinct column names and one numeric probability column per model, with observations in the same order. Keep the original precision and omit identifiers and labels. The tool reports only counts. Element *j* of `simultaneous_maxima` counts rows where exactly *j* members reach their individual maximum. `without` recomputes the mean after dropping each member. Quantized, rounded or deliberately clipped scores can produce legitimate ties. This is an inspection aid, with no automatic pass threshold. Results use exact equality in binary64. It cannot check row alignment. Runtime grows quadratically with the number of models. Use `.venv/bin/python -B plateau.py --replay replay` after the full fit to repeat the leave-one-out analysis.

### Did changing the activation help?

We retrained from scratch on the original training pool only. We assigned 4,252 stars to fitting, 1,384 to calibration and 1,388 to the internal challenge. Each arm used the same three seeds and 10 passes. The only training change was replacing the penultimate ReLU with LeakyReLU. We also tested a fitted rescaling on each arm. All 2,051 challenge events came from the training pool of the earlier study. This is a follow-up prompted by the original failure.

| Challenge scores | Per-star Brier ↓ | Average precision | Misses / 493 | False promotions / 1,558 | Review slots | Wrong auto routes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original activation | .08989 | .88511 | 83 | 81 | 557 | 24 |
| Changed activation | .07358 | .90391 | 69 | 82 | 543 | 31 |
| Original, rescaled | .07933 | .88511 | 55 | 111 | 560 | 24 |
| Changed, rescaled | .07348 | .90391 | 66 | 83 | 564 | 22 |

Misses and promotions use the event cutoff of 0.5. The last two columns use the original Holm review rule across whole stars. ROC AUC was .96591 vs .96949. The change in average squared probability error per star was −.01631 [−.01999, −.01223] before rescaling and −.00585 [−.00862, −.00312] after, with 5,000 paired whole-star resamples. These intervals condition on the fitted models. A better probability score came with **seven more wrong automatic decisions** before rescaling. After rescaling the revised model missed 11 more candidates at the event cutoff.

**The intervention failed its declared test.** The original ensemble needed a tie of at least 5% to demonstrate a recurring problem. Its largest tie was one event, just like the modified ensemble. The per-model finding above is a reason to inspect individual members. It does not rescue the original hypothesis or show a reliable fix on another survey. The initial calibration run raised numerical warnings during matrix products. We checked equivalent dot products and scalar derivatives, and require the entire rerun to reproduce the original results exactly.

## A different decision · which labels deserve another look?

A model error can also flag a disagreement between catalogs. We linked original events to a [later DR25 catalog](https://exoplanetarchive.ipac.caltech.edu/docs/Kepler_KOI_docs.html) by host, orbital period and epoch. Of 81 original model errors, 70 had a unique match and 13 of those had a different binary decision in DR25. Among matched agreements it was 10 of 504. This was an exploratory finding. No labels were overwritten.

We then [locked a secondary question](label-audit.md) and used the other 1,342 calibration stars, whose later labels had not been scored in this comparison. Every approach spent 134 slots. All stars were ranked before any future matching, including the 801 with no unique match. Of 541 matched stars, 42 had documented differences.

| Priority | Differences found | To candidate | From candidate | Paired advantage of disagreement |
| --- | ---: | ---: | ---: | --- |
| Disagreement with the existing label | 31 | 17 | 14 | Reference |
| Disagreement percentile within each class | 30 | 17 | 13 | +1 [−2, 5] |
| Model uncertainty | 18 | 8 | 10 | +13 [6, 21] |
| Weakest fitted signal | 1 | 0 | 1 | +30 [21, 40] |

This is a useful distinction for label review. A model can be very confident in a decision that conflicts with a recorded label. An uncertainty queue can skip it. **The proposed rule did not beat every alternative reliably.** The less restrictive period and phase match returned 33 vs 32, 18 and 1, respectively. Later matching is highly selective. Only 18 of 134 weak-signal selections had a unique match, compared with 123 for disagreement. Unmatched cases have no verified change. They may still merit review. Different survey procedures and historical catalog revisions can explain a discrepancy. These rankings have no evidence of improving another dataset.

Run `.venv/bin/python -B labels.py replay` for the separate live archive check against [all secondary results](labels.json). It fails on input or outcome drift. To generate three lists on your own earlier labels, use `python3 -B prioritize.py labeled.csv 20 priorities.csv`. Replace 20 with a source budget. Use the calibration CSV format above, with out-of-sample scores from models that never saw those sources. This command reads no later labels. It cannot audit your training history. The full replay independently checks every ranked position.

## Sources and limits

This research has made use of the NASA Exoplanet Archive, which is operated by the California Institute of Technology under contract with NASA. Credit the [Kepler mission](https://science.nasa.gov/mission/kepler/), the DR24 human labels and [Shallue and Vanderburg (2018)](https://arxiv.org/abs/1712.05044) for the observations and preprocessing. Obtain the [original files](https://drive.google.com/drive/folders/1Gw-o7sgWC1Y_mlaehN85qH5XC161EHSE) from their publisher. Original Osvyn code is MIT-licensed. That license does not cover upstream data. No original curves, individual labels table, weights or creator videos are bundled.

The model and task differ from [ExoMiner](https://arxiv.org/abs/2111.10009), which uses additional diagnostics. [Learn then Test](https://arxiv.org/abs/2110.01052) motivates the risk tests. They rely on independent, similarly distributed calibration stars and fixed models. Star grouping alone cannot rule out instrument or observing-period effects. Inspired by [SEAL](https://scale.com/blog/leaderboard), the same model, action definitions and budget apply to every policy. Following the correction practice of [MultiChallenge](https://labs.scale.com/blog/multichallenge-update), the failed frozen hypothesis and subsequent diagnosis have separate records. No affiliation, external replication, scientific discovery or deployment claim is implied. Cite this version and the commit. Report minimal synthetic counterexamples in [Issues](https://github.com/astonliao/osvyn-research/issues).
