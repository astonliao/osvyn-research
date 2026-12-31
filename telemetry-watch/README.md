# When a telemetry alert actually arrives

**Osvyn Research · historical replay, version 1.0.0**

An alarm peaks at sample 5,024. Its label ends at 5,030. The detector needs eight more readings to confirm the peak, so the first actionable alert arrives at 5,032. Scoring that peak as a detection gives this detector credit for an event it missed. The example comes from channel E-1 in the archived SMAP observations. You can replay it one reading at a time.

For an engineer deciding which alerts to send to a reviewer, the decision also changes with the channel mix. The three-predictor detector passed the [frozen comparison](protocol.md). A stronger exploratory control sent fewer false alerts at the primary target. Dropping a single channel prefix reversed the primary ranking. **Check the tradeoff on your own channels before switching.**

## Reproduce the result

Run inside this directory. Tested with CPython 3.9.6, NumPy 2.0.2, system curl, CPU only. Public network access is needed on the first run. It reads the upstream data sequentially, checks the hashes in [sources.json](sources.json) and caches only the univariate series, forecasts and labels. Use a new destination for each completed run.

```sh
python3.9 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B run.py
```

Open `replay/report.html` locally. Move the detection target and exclude the E channels. `replay/notices.csv` contains every notice from the matched three-predictor comparison. `test.json` includes the per-channel accounting. The program checks the full output digests after rounding numbers to eight decimal places against [reference.json](reference.json). Numerical or input drift can fail the check. Inspect the individual reports before drawing conclusions. An interrupted download can resume if the destination contains only `cache`. Otherwise use `--directory another-folder`.

## Use it on a stream

This second implementation works with the Python standard library alone. Run the example after reproducing the study.

```sh
.venv/bin/python -B online.py replay/train.csv replay/readings.csv my-notices.csv --cut 4.6836133452496815
```

Find peak 5024 and decision 5032 in `my-notices.csv`. The example uses the fixed development cutoff. The first file has one column named `value` with at least 25 finite training values. The incoming columns are `value,prediction`. Supply at least 12 warm-up readings with empty forecasts, followed by at least 17 consecutive observations with forecasts made before seeing their targets. Rows represent consecutive ticks starting at zero. Use one file per series and a new output path. On a malformed row or gap the command stops. Discard any partial file. For live integration, call `online.Monitor.observe(value, forecast)` once per sample. Reinitialize after a gap and count the warm-up time in any field evaluation. The monitor keeps a bounded history after fitting. Forecast generation is external.

## What changed at the same event count

Development used 27 MSL channels and 36 events. Among five controls, persistence with short smoothing had 127 false alerts at 25 hits. Among three candidate spans, 16 had 101. Both rules and the selection were locked locally before scoring these detectors on SMAP. The catalog and some archived alert results were known from [an earlier replay](../alert-replay/). This is a new comparison on a public benchmark with a held-out mission, without an external preregistration or hidden labels.

Each row below detects **47 of 67 SMAP events** across 53 channels and 413,837 scored channel-minutes. A different score cutoff for each rule matches event counts retrospectively. Events can differ. A first notice counts only if both peak and delivery fall in the same inclusive interval. Later notices in that interval count as repeats. All others count as false, even if an unannotated anomaly was real. Delay is from onset to first valid delivery among detected events. Daily rates use 1,440 nominal samples per channel-day.

| Rule | False | False per day | Repeats | Mean delay in minutes | Median | 90th percentile |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Three-predictor median | 192 | 0.668 | 62 | 85.83 | 43 | 231 |
| Persistence, selected on MSL | 952 | 3.313 | 118 | 119.85 | 40 | 365 |
| Archived LSTM error, span 105 | 572 | 1.990 | 334 | 245.47 | 76 | 596 |
| Archived LSTM error, span 8 | 632 | 2.199 | 488 | 91.57 | 50 | 211 |

Including repeats, the first two methods sent 0.884 and 3.723 unmatched alerts per day. For the 42 events both found, mean delay changed by −25.12 minutes and median change was zero. A paired bootstrap of 53 channels with 2,000 draws gave 95% intervals of −5.522 to −0.231 for false alerts per day and −108.15 to +16.65 minutes for mean delay across each rule's own detections. These intervals hold score cutoffs fixed. They omit uncertainty from selection. Correlated channels can make them too narrow.

**Fixed-cutoff transfer.** Without SMAP threshold selection, the MSL cutoffs found 46 of 67 events each. The median rule sent 181 false alerts with mean delay 86.93 minutes. Persistence sent 916 with mean delay 97.39. The comparison cannot establish future operating rates.

## Where the apparent gain breaks

- **Stronger controls, evaluated after the frozen test.** Giving the archived LSTM residual the same adaptive background and smoothing produced 149 false alerts at 47 hits with 124.94 minutes mean delay. The median sent 43 more false alerts and had 39.11 minutes shorter mean delay. The paired rate difference interval was −0.236 to +0.789. At 45, 50 and 55 hits the false counts were respectively 117 vs 120, 276 vs 405 and 1,409 vs 604. No consistent winner.
- **Channel mix.** Excluding E-prefixed channels and matching 34 events gave 138 false notices for the median vs 88 for persistence. On A-8 alone the median sent 78 false alerts vs zero while finding an event missed by persistence. Resampling ten name prefixes as clusters instead of channels put zero inside the primary rate interval. Prefixes are a stress test, without verified hardware groupings.
- **Clock convention.** Backdating the very same 301 notices to their peaks gives 48 hits and 76.71 minutes mean delay. Actual delivery gives 47 hits and 85.83. A separate scalar implementation reproduced all 301 notice times, 47 hits, 62 repeats and 192 false alerts. Both implementations are by Osvyn.
- [Full results](reference.json) include the level, autoregressive, maximum, mean and single-predictor controls. The exploratory comparisons reuse inspected data. They require fresh confirmation.

## What Osvyn built

We fit a regularized 12-lag forecaster per channel using only its upstream training series. For the archived LSTM, that forecaster and last-value prediction, we scale errors using training differences. We smooth each error, divide by its own earlier clipped background and take the median. A high score then requires agreement by at least two predictors. The same local peak rule, eight-sample wait, input bank and compute allowance apply to every arm. This compares alert policies with precomputed forecasts. Training cost of the archived network is excluded. The controls do not reproduce the original Telemanom batch search.

The source reader, detector, independent streaming implementation, event matching, error audit, sensitivity tests and interactive report are Osvyn work. This extends [Osvyn's evaluation guidance](https://osvyn.net/solutions/evaluation-splits/) to time-dependent review decisions. [SEAL](https://scale.com/blog/leaderboard) motivated matched comparisons and [MultiChallenge](https://labs.scale.com/blog/multichallenge-update) motivated publishing an explicit edge case with its scoring rule. See also [Kim et al. on time-series evaluation](https://arxiv.org/abs/2109.05257).

## Sources and limits

Credit to Hundman et al., [Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding](https://arxiv.org/abs/1802.04431), [Telemanom code and labels](https://github.com/khundman/telemanom/tree/2e6c5b6c3558e7835601519b7bdef37c649bdbdc), [upstream terms](https://github.com/khundman/telemanom/blob/2e6c5b6c3558e7835601519b7bdef37c649bdbdc/LICENSE.txt) and the [appleparan data mirror](https://huggingface.co/datasets/appleparan/telemanom/tree/2d22e1061be83a88b7b9e48df35163d5147adc9d). The MIT license covers original code. Observations and archived model outputs remain upstream under their respective terms. No mission affiliation, endorsement, deployment or scientific certification is implied.

The mirror and upstream label files matched byte for byte. Both conflicting P-2 rows were excluded. T-10 lacks a corresponding label record. The reader checks array type, length, width, hash and finiteness of the selected values. It reads the first measurement column and pairs forecast i with observation i+250, omitting ten trailing ticks. Run `.venv/bin/python -B alignment.py replay/cache` to independently reconstruct the upstream smoothed errors, including their early replacement convention for the audit only. All 80 channels agreed within 0.0000001 at offset 250. Offsets 249 and 251 failed for every channel. This checks file alignment, without establishing physical timestamps, upstream normalization causality, ground truth or complete anomaly labels. The [author's cadence clarification](https://github.com/khundman/telemanom/issues/8) supports the nominal SMAP rate. MSL intervals vary, so its delay is measured only in slots.

Cite this release by commit and cite the original data paper. For a discrepancy, share the commit, rule and a minimal non-sensitive example in [Issues](https://github.com/astonliao/osvyn-research/issues).
