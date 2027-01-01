# A distinct MRI file can be a poor test of generalization

Osvyn Research · [Fix an existing split](split.md) · [Audit a model choice](guide.md) · [Offline exercise](lab.html) · [Sources and rights](sources.md)

We stopped our first U-Net experiment before training. Every one of 484 labeled MRI cases had a distinct key and a distinct image digest. Yet 43 of the closest pairs crossed from training to evaluation. The holdout would have put very similar observations on both sides of the decision.

This study concerns our own partition of the public **training** portion of Medical Segmentation Decathlon Task01. Neither the official hidden test set nor any other researcher's reported score was evaluated. We cannot establish patient identity from the archive. All interpretations below are about research evaluation. No clinical use.

## How much could it matter?

A simple method that copies the nearest training mask scored **0.408 with related records allowed and 0.105 with them barred** on the original 164 evaluation positions. We held the candidate count equal for each query. The paired difference was +0.303 with a 95% family resampling interval of +0.240 to +0.367. This deliberately contaminated test ran only after the main predictions had been locked.

Of the 81 exposed positions, 77 benefited from allowing relatives, one lost 0.030 and three kept their original match. All 83 unexposed positions kept their match. The smallest gain across reference-volume quartiles was +0.231. The losing example improved whole-region overlap but lost more on the other two regions. Similarity is an imperfect retrieval rule. The [diagnostic](diagnostic.json) includes both arms and the original denominator.

### Did the network show the same effect?

We separately ran a [balanced experiment](exposure.md) using **only the fit pool**. Two networks shared 102 cases and differed in which 26 close relatives they saw. For each of 52 targets we compared the network exposed to a related scan with the other network. Then we repeated the design with a different random assignment and seed.

| Training experiment | With a near copy | Without one | Paired gain | Improved / declined |
| --- | ---: | ---: | ---: | ---: |
| First assignment | .7937 | .7684 | +.0253 | 35 / 17 |
| Second assignment | .7814 | .7584 | +.0230 | 32 / 20 |

The average gain was **.0242** with a 95% resampling interval of **.0078 to .0438** across 53 participating families. Our prediction of at least .030 **failed**. The network result was much smaller than the nearest-mask difference. The designs and cohorts differ, so do not use their ratio to adjust any published score.

The effect was uneven. Core overlap had the largest mean change in both runs. The largest-volume quarter lost .0132 on the second assignment and one case lost .176. The two networks also differed by .297 and .051 in absolute mean overlap on their respective unexposed sentinel pairs. These are just two cases per trial. Changing 26 training examples together can also change performance for reasons unrelated to a particular relative. The interval resamples the cases in these fitted designs and cannot capture the full variation from retraining. [All four fits, side-specific effects and counts](exposure.json)

## Repair with a checkable minimum

We examined all 116,886 pairs. An exploratory screen found 114 disjoint pairs with extremely similar intensities. On a second traversal of the 7.61 GB archive, **109 of those pairs shared an identical pattern of zero and nonzero values across all 35,712,000 positions**. The complete intensity arrays still differed. This pattern includes large empty areas and can reflect preprocessing.

Blocking 401 possible relationships, including less certain links based on spatial support, gave 292 connected groups. We moved 108 records, reducing crossing links from 231 to zero while keeping the exact split sizes. We can prove that 107 moves would force an odd number of training cases. [Proof and reusable solver](split.md) · [Complete counts](screen.json) · [Original stopping rule](recipe.md) · [Pre-fit amendment](repair.md)

We found six equal pairs of full-resolution nonempty reference masks in the post-lock check. None crossed a family. Missed relationships and unnecessary grouping both remain possible. These groups reflect evidence about the scans, without verified site or patient linkage.

## The proposed training change failed

We trained four compact two-dimensional U-Nets from scratch, two per objective, with identical starting weights within a seed, four MRI sequences and 2,480 updates per fit. We compared an auxiliary loss over separate classes with one over nested regions. The repaired groups supplied 256 training, 64 development and 164 held-out cases from 156, 42 and 94 image families respectively. Every labeled case remained in the study. A model never trained on a linked evaluation case in this primary comparison.

| Held-out Dice | Separate classes | Nested regions | Paired change |
| --- | ---: | ---: | ---: |
| Whole | .8581 | .8554 | −.0028 |
| Core | .7388 | .7340 | −.0048 |
| Enhancing | .7237 | .7142 | −.0095 |
| Mean | **.7735** | .7679 | **−.0057** |

The 95% family bootstrap interval for the mean difference was −.0150 to +.0025. Equal weighting by family gave −.0093. The two single-seed changes were +.0010 and −.0049. The smallest-volume subgroup averaged .6672 versus .6542. The lowest subgroup-region result was core in that subgroup, .6023 versus .5977. The minimum case-level change was −.395. A constant background result scored .0020 overall.

We score all 31 sampled 48×48 planes together per case. Each region receives 2TP/(2TP+FP+FN), one for two empty masks, zero for exactly one empty mask. Small structures can vanish on this grid. One enhancing reference was empty. Only the separate-class ensemble predicted it empty. As a sensitivity check, averaging each region over its nonempty references narrowed the overall difference to −.0036. There is no basis here to recommend the new loss or compare these scores with full-resolution systems.

[Protocol](protocol.md) · [Fitted model fingerprints](fit.json) · [Development](development.json) · [Held-out results, pooled scores and intervals](test.json)

## Six changes can reverse a lead

The reference uses 1 for edema, 2 for non-enhancing tumor and 3 for enhancing tumor. A [real documentation question](sources.md) led us to test swapping 2 and 3. The two prediction sets were fixed. Whole and core overlap stayed identical for **every case**. Mean enhancing Dice fell from .724 to .145 for one ensemble and .714 to .163 for the other. The aggregate ranking reversed. These changes were deliberately introduced for testing.

For a collection with unknown import histories, allow any permutation of the three foreground codes independently by case. Only **six** substitutions are needed to erase the observed lead. Restricting the possible mistake to exchanging 2 and 3 takes at least 15 cases. Conversely, a reviewer who always confirms the incoming mapping can establish a strict lead with **70** checks under the wider uncertainty model. A separate exact calculation checked that 69 cannot suffice. The comparison below gives all methods the same rigorous stopping test.

| Inspection order under confirming answers | Checks |
| --- | ---: |
| Largest gain in the guaranteed paired margin | **70** |
| Widest score interval | 85 |
| Most model disagreement | 117 |
| Random order, mean over 1,000 orders | 134.8 |
| Complete inspection | 164 |

The best deterministic alternative needed 15 additional checks. A 5,000-draw paired family resampling analysis put the difference in review fraction between .019 and .413. These are constructed decisions, without observations of human review time. If a single trusted import key covers every file, verifying it once can beat all case-based strategies. Certifying this finite ranking does not prove either model is better on new data.

**An optimization that barely helped.** We also simulated five homogeneous imports. Each of 7,776 assignments was evaluated against all 120 fixed review orders with early stopping. At a hypothetical 90% probability of each key being correct, adapting the next question saved just .000029 checks in expectation compared with the best fixed order. Even with uniform uncertainty the saving was only .0031. This missed our .1 target. A fixed widest-first order tied the best fixed cost under both scenarios. Keep the simple order in this example. A real import that mixes conventions defeats the grouping assumption.

Download and open [lab.html](lab.html) locally to try different import keys. It uses rounded results for groups of 32 or 33 cases. We verified the decision under every assignment after rounding. [Batch assumptions](batches.md) · [Use your own aligned masks](guide.md)

## Reproduce

We tested the pinned CPU environment on Apple silicon, macOS and CPython 3.9.6. Other platforms can change numerical results. The strict replay stops on a difference. Use a private directory on a trusted machine. The two archive traversals transfer about 15.22 GB in total. The reader retains reduced grids and private verification records locally. Dependency installation and training take additional storage and time.

```sh
python3.9 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B reproduce.py ../mri-work
```

The last line runs the checks and all eight fits. For a verified cache from this version only, pass `--cache ../mri-work/inputs` with a different empty output directory. Cache mode verifies the derived grid, source fingerprints and cohort before training. The public results omit individual case profiles. The verifier compares all published fields and a digest of each full private report, including the omitted measurements. Never publish the output directory. For a quick check without an archive, try `.venv/bin/python -B certificate.py --example` or the [split example](split.md). Those examples test the tools only.

The [original code](LICENSE) is MIT licensed. Read the [data credit and terms](sources.md) before reproduction or reuse. Please report reproducibility issues using version, environment and aggregate counters only. Keep protected information, including source keys and paths, out of issues.
