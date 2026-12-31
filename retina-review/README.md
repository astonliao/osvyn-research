# When a good outline hides a bad measurement

**Osvyn Research · Retinal image review 1.0** · [Study protocol](protocol.md) · [Implementation choices](design.md) · [Results](reference.json) · [Source fingerprints](sources.json)

We trained two small U-Nets on paired eye photographs to segment the optic disc and cup. A reviewer could look at the overlap of the larger outline and come away reassured. **15 of 19 eyes with a large vertical ratio error still had disc Dice of at least 0.90.** Our proposed queue left ten flagged eyes unreviewed. All ten had high disc overlap.

We also built an [offline intake checker](intake.py). It holds marked copies, unsupported transformations and crossed participants out of a proposed split. The tool requires an authorized copy of the trusted source. Three attempts to recognize marked images by sight alone failed at least one of the two operating limits.

**Research on dataset quality only.** The measurements describe agreement with reference outlines. No clinical attributes, diagnoses or treatment decisions enter the study. Do not use these models or flags for care.

## Two ways a training set can go wrong

The [PAPILA v2 archive](https://figshare.com/articles/dataset/PAPILA/14798004/2) distinguishes the original photographs from display copies with outlines. An indiscriminate search for JPEGs finds **976 different byte sequences**, despite only 488 original photographs from 244 people. The author directories identify the roles. Keep that information. There is no claim that the authors mixed them up.

We deliberately simulated a bad split for 100 seeded permutations. An average of 155.78 of 195 test files had another version of the very same eye in training. Counting the fellow eye too, 193.16 had a participant in common with training. Holding out 49 whole participants instead left zero conflicts among 196 files. These are simulated file assignments. Neither training nor the segmentation evaluation ever saw a marked-up display copy as input.

A second problem survives proper grouping. An apparently good mask can still have an inaccurate vertical extent. We evaluated overlap and ratio error separately using two reference outlines per structure and eye.

## Reproduce from the publisher

Use an authorized research machine with private storage, curl and CPython 3.9.6. Tested on Apple Silicon, CPU only. The [pinned dependencies](requirements.txt) include PyTorch 2.8.0, NumPy 2.0.2 and Pillow 11.3.0. Use a fresh environment and run these commands from this directory. Keep outputs private. The loader reads ranges from an approximately 591 MB archive. It decodes selected JPEGs and polygon coordinates only. It never extracts a general directory, runs an upstream notebook or processes clinical spreadsheets.

```sh
python3.9 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B run.py
```

The last command is the full replay. It runs 24 tests, checks the 2,928 source members, trains both networks, freezes the development choices and weights, evaluates the reserved group and compares all study results to [the aggregate reference](reference.json). Review the results even when the replay passes. The comparison includes rejected predictions. An archive change, blocked HTTP range, decoder change or different floating-point arithmetic can prevent exact reproduction. The independent audit checks aggregation and all queue counts, then regenerates the paired interval against the selected control using scalar ranking.

To inspect the source without fitting, run `.venv/bin/python -B archive.py replay/cache` in an otherwise unused location. To train again from a verified cache, add `--cache replay/cache --directory next-run` to the reproduction command. Use a new output directory each time. The reader accepts a cache missing only the unused training display copies if their approved source and conversion digests are still present. The source digest hashes the ordered member digests. It is not a digest of the entire ZIP.

### Run an intake example

After obtaining the cache, run `.venv/bin/python -B example.py replay/cache`. The example makes private temporary copies from three real development photographs with different filenames and transformations. The checker holds the first split because one person's eyes cross the train and test boundary. It allows the second after both eyes move to training. No images or names appear in the report.

For your own review of a PAPILA export, save a local CSV beside the files. Provide columns `file,partition`, one plain filename per row, with train, validation or test as the partition. Use only the trusted local cache. Run this command.

```sh
.venv/bin/python -B intake.py replay/cache batch.csv
```

An empty list, an unknown input, duplicate eye, crossing participant or unsupported input fails the check. The command emits counts only. An accepted export proves membership in this set of supported files or pixels and grouping **within the given list**. It cannot detect an omitted record, verify consent, prove a model's training history or establish file authorship. Protect the local cache, which contains both the reference images and its membership index.

## How the image comparison was run

The [protocol](protocol.md) assigns both eyes to the same group. The training sample contained 146 participants, development 47 and evaluation 51. Earlier work inspected agreement between outlines in a different task, including aggregate information from some of these people. No previous image model outcomes were used. This is an internal test on one collection.

Each network has 66,010 parameters. Each saw 292 full-field images over 32 passes with the same loss, augmentation and CPU budget. The only inputs are the original image and a fixed coordinate grid. No reference crop is supplied. JPEG reduction produces a 322 by 242 grid, including the partially filled last row. Polygon filling uses original coordinates at eight-pixel cell centers. Coordinates use x for columns and y for rows. The network receives a further twofold reduction, normalized per image and padded. Its output is interpolated back to the evaluation grid. Development selected a 0.50 cutoff for each structure. The constrained rule keeps the largest connected disc and largest cup within it.

Dice is twice the common area divided by the sum of the two areas. Two empty masks score 1 and only one empty scores 0. Ratio is cup height divided by disc height. Error is absolute difference, capped at 1. Undefined measurements score an error of 1. All intervals below use 2,000 paired whole-participant bootstrap samples. They condition on these fitted networks.

| Method on 102 eyes | Mean Dice | Mean absolute ratio error | Paired Dice gain of constrained mean over this method |
| --- | ---: | ---: | ---: |
| Thresholded training average | .3243 | 1.0000 | +.4969 [.4623, .5269] |
| Side-specific, area-matched template | .4795 | .1240 | +.3417 [.2926, .3864] |
| Seed 41 | .8251 | .0674 | −.0039 [−.0092, .0023] |
| Seed 79 | .7995 | .0811 | +.0217 [.0136, .0296] |
| Unconstrained mean | .8212 | .0705 | +.00002 [.00000, .00005] |
| Constrained mean | .8212 | .0712 | Reference |

The simple average produced 102 empty cups. The [side-specific baseline](comparisons.md) avoids that failure. The first individual model had the best observed mean. There is no reliable gain over that network here. Enforcing nesting changed very little and slightly increased mean ratio error. The constrained ensemble produced zero empty masks. Its disc Dice was .9270 and .9057 against graders 1 and 2. Cup Dice was .7279 and .7243. The lowest of eight side, grader and structure means was **.7210 [.6678, .7704]** for right-eye cups against grader 2. All three predefined segmentation criteria passed. The graders may share systematic errors, and agreement at reduced resolution does not measure full-resolution quality.

### The queue did not meet its target

An eye is flagged when its average absolute ratio error across the two graders reaches 0.10. This is an illustrative workload threshold. Reviewing a person uses one slot and covers both eyes. Each ranking gets 12 of 51 slots. Compare the average percentile across signals against the signal selected on development. Recompute the decision in each resample. None of the 2,000 draws contained zero flags.

| Priority | Flags recovered out of 19 | Combined advantage in percentage points |
| --- | ---: | ---: |
| Combined | 9 | Reference |
| Threshold spread, selected on development | 8 | +5.3 [−12.5, 12.5] |
| Boundary uncertainty | 7 | +10.5 [−17.7, 20.0] |
| Between-model disagreement | 7 | +10.5 [−9.1, 22.2] |
| Uniform sampling, expectation | 4.47 | +23.8 [1.5, 43.1] |

The required gain was at least ten points with a lower interval above zero against the development winner. One extra flag falls short. The worst missed case had a .2232 mean absolute ratio error despite .9623 disc Dice and .7196 cup Dice.

**Post hoc diagnostic.** Run `.venv/bin/python -B components.py replay/cache replay/evaluation`. This independently recomputes heights and overlap, then changes one height to the corresponding grader's height at a time. Replacing only the cup height would put 18 of 19 flagged eyes below the flag threshold, including all ten missed by our queue. Replacing only disc height would put 3 of 19 below it, including two missed eyes. Groups can overlap. Grader disagreement alone did not force any of the 19 above the threshold. This check uses the answers to isolate the source of errors. It cannot predict which cases a new reviewer will fix.

## Can the pixels reveal annotated copies?

We measured differences within the same image region. In all 102 reserved pairs, the mean absolute RGB change was greater near the graders' boundaries. The average excess was 9.65 [9.53, 9.77] intensity units. Those reference boundaries were unavailable to the warning rules. Each condition has 102 originals and 102 displays. Recompression uses a fixed JPEG quality of 80 on the reduced images.

| Filename-free warning | Native displays found | Originals falsely flagged | Recompressed displays found | Originals falsely flagged |
| --- | ---: | ---: | ---: | ---: |
| Original color score | 101 | 29 | 90 | 1 |
| Local concentration follow-up | 102 | 34 | 87 | 1 |
| Separate rules given the compression condition | 101 | 0 | 97 | 5 |

The [follow-up](integrity.md) tested a specific explanation for the development failure. Local concentration made things worse. Even with compression information, no rule met 95% sensitivity and at most 2% false alarms in **both** conditions. Keep the original source and transformation history.

The [trusted intake check](ingestion.md) has more information. Matching the original byte digest alone missed all 102 clean images after resizing. Registering the approved reduced pixels recovered all of those, and adding the known quality-80 conversion recovered all 102 of those too. No display copy was accepted in any supported condition. All 102 originals at the unsupported quality of 72 were held for verification. These are controlled transformation checks on the same 102 sources. They do not establish performance on new collections.

## Attribution and limits

Use [PAPILA v2](https://doi.org/10.6084/m9.figshare.14798004.v2) under its [publisher terms](https://figshare.com/articles/dataset/PAPILA/14798004/2) (GPL 3.0+ as displayed). Credit [Kovalyk et al., Scientific Data, 2022](https://doi.org/10.1038/s41597-022-01388-1). The paper describes anonymization and consent. PAPILA is distinct from [REFUGE](https://refuge.grand-challenge.org/Background/). Credit the [U-Net architecture](https://arxiv.org/abs/1505.04597). Osvyn's original code uses the MIT license. It conveys no rights to the upstream data. We provide code and aggregate findings only. Do not share images, masks, weights, individual scores, attributes, logs containing identifiers or identity mappings.

This project applies [Osvyn's source grouping principle](https://osvyn.net/solutions/evaluation-splits/) and the [SEAL](https://scale.com/blog/leaderboard) lesson of holding the evaluation conditions fixed. Every ranking uses the same images, fitted models and budget. Inspired by [MultiChallenge](https://labs.scale.com/blog/multichallenge-update), we retain failed tests alongside separately named diagnostics. No affiliation, external replication or clinical performance claim is implied. Cite the source data and the exact code commit. Report issues only with artificial examples.
