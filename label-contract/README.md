# Are the right labels getting through?

Osvyn Research · [Test a converter](probe.json) · [Audit the class meanings](audit.py) · [Verify the minimum](proof.md) · [Sources and rights](sources.md)

If one team numbers objects from zero and another uses COCO's sparse identifiers, adding one seems plausible. It turns compact class 16 (dog) into sparse class 17 (cat). Across 36,781 actual validation annotations that shortcut would produce **19,189 wrong but valid class IDs**, 1,768 invalid IDs and 15,824 correct ones. This is a deliberately introduced mistake. A full range and vocabulary check can also stop this import.

## A small, exact test for a converter

The [595 records](probe.json) cover every category on at least two distinct images. **40 is the smallest possible number of images** under this requirement for the pinned COCO validation set. A verifier checks the proof with integer arithmetic. This is a result about a finite annotation table. No photographs, training, external accounts or installed packages are needed for the offline test.

Inside this folder with Python 3.11, run `python3.11 -B importer.py --demo`. Expect a hold for the plus-one mistake and 595 verified rows for a correct table.

For a real integration, pass each row of [probe.json](probe.json) through your own importer. Rows contain image ID, annotation ID and compact class ID in that order. Return the same triples with the third field replaced by the sparse COCO category ID. Keep the annotation and image keys intact. Run `python3.11 -B importer.py result.json`. Order may change. An incorrect value, extra row, duplicate or partial image causes exit 2. One completely missing image is permitted and reported. Use [expected.json](expected.json) for debugging. Keep the expected answers separate from the converter.

| Design for all 80 classes twice | Images | Labels | Losses that break coverage |
| --- | ---: | ---: | ---: |
| Most outstanding classes first | 48 | 651 | 0 |
| Rarer classes first | 45 | 605 | 0 |
| Certified minimum image count | 40 | 595 | 0 |
| Single coverage only | 20 | 338 | 20 |

For all 40 choices of one missing image, every one of the 6,320 fixed substitutions of a class by another would change a surviving record. We checked that condition by enumerating the 252,800 combinations. We also verified changed records in memory for each source class in the tests. Single coverage leaves 4,819 of 126,400 combinations without a witness. Across 1,000 random sets of 40 images the median number of categories covered twice was 26, with 2.5th and 97.5th percentiles 19 and 33. None reached 80. [All counts](coverage.json) · [Follow-up design](cover.md).

**Limit.** The probe cannot certify an arbitrary program. A fault confined to annotation 283 passes because the record is absent. Each fixed substitution must apply consistently to the class. The test assumes stable identifiers and exact preservation of objects. Do not score predictions with this selected set. It is deliberately unrepresentative.

## When the disagreement is in the sources themselves

We found opposing definitions on the [AUC23 lung candidate deposit](https://zenodo.org/records/8042115) and in its [data dictionary](https://zenodo.org/records/8042115/files/dataset.json?download=1). We matched the file checksum, verified the description against the DOI metadata and counted codes locally.

| Code | Records | Meaning in description | Meaning in file |
| --- | ---: | --- | --- |
| 0 | 5,753 | Present | Absent |
| 1 | 941 | Absent | Present |

Every one of the **6,694 interpretations** would change. The two descriptions of the deposit share a source. They are not two independent votes. The [reference loader](https://github.com/DIAGNijmegen/auc23-baseline/blob/25acc2c039b4c4a77f9bfc1bc679ae7b8c41f143/universalclassifier/training/dataloading/dataset_loading.py#L27) reads the numeric target. A [binary exporter](https://github.com/DIAGNijmegen/auc23-baseline/blob/25acc2c039b4c4a77f9bfc1bc679ae7b8c41f143/universalclassifier/inference/predict_grand_challenge.py#L83-L84) selects column 1. A [template](https://github.com/DIAGNijmegen/auc23-t2-algorithm-container-lung-nodule-ct-false-positive-reduction/blob/775099ce0e2f484f89d523acb330d1f7b9e97481/task_config.json) names a malignancy risk output, a different concept from presence. Names alone cannot establish deployed behavior or adjudicate the conflict.

**Hold the handoff until the publisher confirms the intended code, event and output.** No relabeling. This checks public metadata. There was no image inference, measurement of historical model error, verification of clinical truth or test of false positives per scan.

## Test a chain of class translations

Run `python3.11 -B run.py --example`. A valid translation returns [5, 4, 4]. The same IDs sent to a different task are held. [Use your own declarations](proof.md). A reviewer must specify the permitted concepts, aliases, routes and outputs independently. If both sides describe the same wrong task, every method can pass it.

We also tested [four published language model configurations](reference.json). Two MNLI systems order contradiction and entailment opposite to GLUE. A valid permutation fixes the handoff. These different conventions are legitimate. DistilBERT SST-2 agrees after case normalization. The MRPC configuration lacks an explicit ID dictionary, so we abstained. This uses configuration files only.

| Check | Allowed of 3,160 incorrect COCO pair swaps | Allowed of four other controlled faults | Unnecessary holds on four valid mappings |
| --- | ---: | ---: | ---: |
| Numeric bijection | 3,160 | 4 | 0 |
| Exact names on transfer | 0 | 3 | 2 |
| Normalized names on transfer | 0 | 3 | 0 |
| Reviewed table on transfer | 0 | 4 | 0 |
| All connections checked against fixed tables | 0 | 0 | 0 |
| Osvyn contract | 0 | 0 | 0 |

A changed destination dictionary, different task, second inconsistent route and undeclared output were separate trials. All connections checked by hand against the same authority can match the tool. The gain is a repeatable check that reports where the handoff breaks. These controlled cases measure coverage of specified faults, with no estimate of their prevalence.

## Full reproduction

From the checked-out directory run **`python3.11 -B reproduce.py`** with CPython 3.11.15, curl and internet access. It runs 23 unit tests, retrieves the public files, repeats the comparisons, verifies both minimum sizes and compares the probe to the source. It downloads the COCO annotations twice for separate readers. A changed source, denied download or mismatch stops the replay. The offline example still works. [Protocol](protocol.md) · [Unrounded results](reference.json) · [Integer certificates](proof.md).

For the plus-one mistake, 4,105 of 5,000 images contain at least one wrong valid ID. The excess fraction of annotations with such errors versus a correct map was 52.17 percentage points, with paired image resampling interval 50.85–53.58. Unchanged compact IDs would misassign 23,619 and yield 13,162 invalid values, with excess 64.22 points [63.14, 65.27]. The crosswalk reconstructed all 36,781 annotations. Each interval uses 2,000 resamples of 5,000 images with replacement, keeping objects together. Rows include crowd annotations. The exact optimization does not depend on this resampling.

Like a correction to an ambiguous benchmark item, an unresolved meaning stays visible and separate from quantitative performance. This is an internal Osvyn study. No claim of first discovery, author error in actual training or independent adoption.
