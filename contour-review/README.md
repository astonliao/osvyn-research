# Contour Review

**Osvyn Research** · v1.0.0 · Can disagreement on one annotation tell you which related item deserves a second look?

**This test did not justify changing the review policy.** We checked paired retinal outlines from two observers. At a budget of 49 second reviews, prioritizing the largest disagreement in the first eye found 3 of 8 large disagreements in the other eye. It missed five. That result is too uncertain to establish an advantage over uniform sampling. The question concerns label review. It does not test diagnoses, patient risk or clinical performance.

### Reproduce

From this directory with CPython 3.11.15, run the analysis offline. Only the standard library is needed.

```sh
python3.11 -I -B run.py
```

The [input](agreement.json) contains paired agreement statistics derived from public annotations. Each side is [cup Dice, disc Dice, absolute difference between the two vertical cup-to-disc ratios]. No photographs, clinical attributes, contour coordinates or subject IDs are included. The first side is right. Run `python3.11 -I -B test.py` for an independent pixel-in-polygon check, empty masks, a known ratio and a review queue example.

### What the test can tell a review team

A lead has already obtained two opinions on every right-eye annotation. Before looking at the second observer's left-eye outlines, the lead can choose a quarter of the corresponding left eyes for double review. The flag is an absolute observer difference of at least 0.10 in the vertical ratio. This is an illustrative audit rule. Neither observer is assumed correct.

| Choice at the same review budget | Flags found | Flags missed | Reviews below flag threshold |
| --- | ---: | ---: | ---: |
| Largest right-eye ratio difference | 3 | 5 | 46 |
| Lowest right-eye cup overlap | 2 | 6 | 47 |
| Uniform selection, expected | 1.98 | 6.02 | 47.02 |

Against uniform expectation, the fraction of flags found increased by 12.75 percentage points (paired 95% patient bootstrap interval −24.75 to +50.25). Against overlap ranking the difference was +12.50 points (−33.33 to +57.14). The widest missed difference under the first policy was 0.144. Only eight left eyes met the rule. The planned requirement of a positive lower bound failed. There were no zero-event resamples among 2,000 draws. The 46 development pairs were separate from the 198 evaluation pairs. The development result was 0/2 for both rankings.

| Held-out subgroup | Mean cup Dice | Mean disc Dice | Mean absolute ratio difference |
| --- | ---: | ---: | ---: |
| Left, 198 eyes | 0.825 | 0.935 | 0.0347 |
| Right, 198 eyes | 0.829 | 0.937 | 0.0374 |

The lowest mean overlap was for left-eye cups. For binary masks Dice is 2TP / (2TP + FP + FN). Both empty scores 1 and exactly one empty scores 0. No masks were empty. The measurements use straight polygon edges and vertical coordinate extents. They can differ from spline contours, area ratios or other rasterizers. The original dataset includes annotation quality checks. A collection before adjudication may have different disagreement patterns. Avoid generalizing from one collection and two observers.

### Method and provenance

[Protocol](protocol.md) · [Machine-readable results](results.json) · [Osvyn on reviewer calibration](https://osvyn.net/solutions/reviewer-calibration/)

Credit [Kovalyk et al., Scientific Data 9, 291 (2022)](https://doi.org/10.1038/s41597-022-01388-1) for PAPILA. We used anonymized public annotation text from [v2](https://doi.org/10.6084/m9.figshare.14798004.v2). [DataCite](https://api.datacite.org/dois/10.6084/m9.figshare.14798004.v2) lists GPL 3.0+. Figshare's API left the license name blank at retrieval. No source data files are redistributed. Original analysis code is MIT. Please cite the paper and Osvyn Research commit.

For an optional source audit with curl and a host permitting byte-range requests, run `python3.11 -I -B source.py | cmp - agreement.json`. It reads archive ranges and decodes only the canonical text contours, skipping suffixed copies. No image or clinical table is processed. A changed archive or unavailable byte ranges should stop the audit. To inspect development data use `python3.11 -I -B source.py --dev > dev.json && python3.11 -I -B run.py dev.json`. Report errors with artificial coordinates. Inspired by the [retinal segmentation idea](https://www.instagram.com/reel/DhldllHJ4eJ/) from @byswergiu.
