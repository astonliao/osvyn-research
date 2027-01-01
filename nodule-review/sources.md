# Reproduce the CT audit

Run from the nodule-review directory in a fresh checkout. The byte comparison targets arm64 macOS, CPython 3.9.6, NumPy 2.0.2 and Apple clang 21.0.0 with C++17. Other numerical libraries, compilers, compression versions or changed upstream bytes can cause differences. Use a private output location. Scripts run one study at a time, request one numerical thread and use no GPU.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements.txt
python -m pip check
```

One reproduction command runs the tests, verifies sources, refits all models, recomputes the test, checks the retrospective result and rebuilds the viewer.

```sh
python -B -Werror reproduce.py ../ct-output
```

Use a new directory. Allow several hours and over 27 GB of network transfers from Zenodo. The reader processes one scan at a time in memory. It retains only verified metadata, input tables, features, digests, models and reports. This still produces research data. Keep the entire output private. No service account, submission or execution of third-party scripts is required.

To repeat with an existing verified source, give a second new output directory and append `--source ../ct-output/source`. Use this also after a network interruption. Completed archives are rechecked against the saved feature and input digests. The reader downloads a partial archive again from its start and compares existing blocks. Never bypass a mismatch. For a smaller check, use the two [local examples](README.md) and `python -B -Werror -m unittest -v`. An intentional malformed-model test exercises the C++ rejection path.

## What is checked

- [Input inventory](inputs.json) covers four complete publisher archive MD5s and byte counts, derived SHA-256s, member CRCs, image orientation, world-coordinate round trips, independent interpolation checks, duplicate scans, candidate coverage and patient grouping. The first reader refused a diagonal direction cosine serialized as 0.99999999999999989. We preserved the coefficients, checked orthogonality and generalized the inverse transform before training. See the [ITK coordinate convention](https://discourse.itk.org/t/metaio-image-rotation-conventions/4525) and [orientation regressions](test_orientation.py). All 300,555 centers were in bounds. A small number of peripheral sample locations required padding.
- [Training](train.json) contains the nine model digests and loss traces. [Development](development.json) fixes model selection. [Test](test.json) reports the observed whole-score groups, attainable budget points and a separately interpolated sensitivity using the greatest sensitivity at repeated false counts. Its main metric does not split tied predictions. The [challenge procedure](https://luna16.grand-challenge.org/Procedure/) uses ten-fold evaluation. We reserved two complete subsets and used two for fitting and development. This is an internal matched experiment.
- [Coverage](coverage.json) separately checks the complete V2 candidate table for 888 scans, 887 distinct deidentified patient keys and 1,186 reference nodules. We matched all 1,557 positive centers among 754,975 candidate marks using location alone. The candidate set reaches 1,166 reference nodules. There were no multiple-reference centers. Patient assignments came from the [TCIA series service](https://services.cancerimagingarchive.net/nbia-api/services/v1/getSeries?Collection=LIDC-IDRI&Modality=CT). The public result contains a digest and counts.
- The bundled demonstration uses 551,065 marks. Its shipped summary reports 548,420 false marks. The distributed command-line cap of 100 permits at most 88,800 marks. We independently count 87,140 false marks with that cap and 543,159 without it under the distributed 10 mm rule for unknown excluded diameters. A separate uncapped 1 mm interpretation yields 548,420. This is a compatibility example. It cannot establish which historical program produced the summary. No demonstration score trains or evaluates our filters.

The reporting lesson comes from [Scale's correction of MultiChallenge](https://labs.scale.com/blog/multichallenge-update). A change to an evaluation rule warrants separate results on identical submissions. Retain score order, state how ignored marks are handled and trace every reported number to that rule.

## Credit and terms

Osvyn Research created the sampling comparison, independent evaluator, export tests and deletion audit. Our software carries the [MIT license](LICENSE). Cite this repository at its exact commit and credit the original data separately. No source images, subject tables, individual results, fitted weights or upstream scripts are redistributed.

- B. van Ginneken and C. Jacobs, [LUNA16 Part 1/2](https://doi.org/10.5281/zenodo.3723295), [release files](https://zenodo.org/records/3723295), [data and annotation criteria](https://luna16.grand-challenge.org/Data/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We transformed the candidate-centered image samples into features, fit classifiers and derived aggregate statistics. See A. A. A. Setio and colleagues, [challenge paper](https://doi.org/10.1016/j.media.2017.06.015) and the [evaluation rules](https://luna16.grand-challenge.org/Evaluation/).
- S. G. Armato III and colleagues, [Data From LIDC-IDRI](https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX), The Cancer Imaging Archive, 2015. [Collection, attributions and publication guidance](https://www.cancerimagingarchive.net/collection/lidc-idri/), [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), [reference database paper](https://doi.org/10.1118/1.3528204). We acknowledge the National Cancer Institute and the Foundation for the National Institutes of Health for their essential part in creating the freely available public LIDC/IDRI database used here.
- [NBIA public API guide](https://wiki.cancerimagingarchive.net/pages/viewpage.action?pageId=217251943) and [TCIA deidentification](https://wiki.cancerimagingarchive.net/pages/viewpage.action?pageId=24283801). Use only authorized, deidentified research data and respect applicable terms. No identifying or linking to real people. The data providers do not endorse this analysis.
