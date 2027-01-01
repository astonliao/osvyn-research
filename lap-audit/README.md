# Which missing finish can change a racing result?

**Osvyn Research · A timing audit, a controller comparison and a tool for deciding what to verify first.**

A reviewer has 51 inferred finishes in a public racing dataset. Which ones could change the fastest three-lap time? Under a simple missing-time model **only flight 162 needs checking**. If it finished within another 60.15095 milliseconds it could still lead or tie. The last position in its log is 24.93 cm short of the gate plane. Whether it finished is unknown.

## Try the decision in a few seconds

In this directory, with CPython 3.11.15, run

```sh
python3.11 -B certificate.py example.json
```

The small example contains three real derived times. The result names 47.1 as the fixed leader and 162.1 as the only contender. The suffix after the dot numbers the three-lap window. Replace the two arrays with your own identifiers and decimal seconds to audit a list under the same rules. The [proof](certificate.md) explains the missing-time assumptions, ties and worst case. The [complete output](certificates.json) uses the entire archive.

## Reproduce from original data

Use the [pinned environment](requirements.txt). Only the Python standard library and a C++17 compiler are needed. For an isolated interpreter use `python3.11 -IB -m venv --without-pip .venv`. From this folder with a new output directory run

```sh
.venv/bin/python -B -Werror run.py replay
```

The program verifies a 445,888,021-byte public archive, retains selected ranges, trains both controller families, evaluates the withheld courses, tests timing assumptions, runs 35 Python tests and additional C++ checks, and compares eleven reports byte for byte. It fetches no executable code for use from the archive. Open **replay/inspect.html** locally to inspect all 483 endings. Select flight 99 for a geometry disagreement or move the delay control for flight 162. Reuse the verified cache with `run.py another-output --cache replay/input`. A different compiler or math library may fail exact comparison. Check the files before attributing a mismatch to a scientific disagreement. The archived data service can throttle requests.

For one unmodified flight use `python3.11 -B timer.py flight.csv` with seconds, XYZ coordinates and cumulative count in columns t, px, py, pz and acc_gate_idx. The three paths are the supplemental timing rule, the observed count transitions and the transitions linked by ordered unit increments. See [timer.py](timer.py) for the seven-gate and terminal assumptions. Do not apply these track-specific rules to a different event without checking them.

## What the archive supports

We independently implemented the timer described in the public supplement. It appends a counter change at the last sample time if the final counter is 21 and y is below 3. We compared that convention with unmodified counters and a strict sequential scan on **all 186 Swift autonomous time trials**. No head-to-head or human trials enter these statistics. Both the 5–10 s single and 15–30 s triple filters kept all reported windows.

| Evidence | Singles | Fastest single | Triples | Fastest triple total |
|---|---:|---:|---:|---:|
| Including inferred events | 483 | 5.1110513 s | 115 | 15.77018460 s · 162 |
| Counter events only | 432 | 5.1110513 s | 64 | 15.83033555 s · 47 |
| Ordered increments | 432 | 5.1110513 s | 64 | 15.83033555 s · 47 |

The two inclusive counts agree with the [paper's time-trial table](https://pmc.ncbi.nlm.nih.gov/articles/PMC10468397/). We use total times for triples. This audit does not establish the disposition of a race, the exact analysis path used for the paper, or an error in the paper. It identifies a question an independent reader cannot resolve from the published logs alone.

Of 115 triples, 51 depend on an inferred event, 44.35% with a file-resampled 95% interval of 35.14–53.78%. Including them also increases the mean single by 22.05 ms [11.85, 32.94]. This reflects changes in which laps enter the mean. The mean triple changes by 81.98 ms [−99.97, 264.64]. Repeated laps on one track can be dependent across files. We found 186 distinct logs and trajectories, no counter jumps and one repeated clock tick with unchanged count in flight 186. [Census and uncertainty](census.json) · [original thresholds](protocol.md)

### Position is a separate source of evidence

A center crossing inside the displayed 1.45 m square appears in 431 of 432 recorded lap endings and seven of 51 inferred ones. The other 44 inferred endings are unresolved. Two implementations agree. Flight 99 on lap one crosses the plane about 2.9 mm outside this illustrative opening. A 2 m square includes it. The supplement's separate point predicate, with 5 cm longitudinal and 1 m lateral and vertical thresholds, accepts 432 recorded endpoint samples and zero inferred ones. We do not assume that predicate generated the counter. A center crossing cannot prove vehicle clearance. [Independent projection](secondary.json) · [geometry protocol](geometry.md)

We deliberately hid known third-lap endings in the 124 reserved files. At the first eligible sample the 39 available third laps had mean absolute errors of 468 ms for crediting a finish immediately, 49 ms for a development median, 622 ms for linear extrapolation and 206 ms for our corrected extrapolation. The latter lost to the median by 157 ms [112, 208]. After inspecting development failures we also tested a previous-lap velocity estimate. It lost by 59 ms [44, 73]. Cutting much closer to the plane mattered. Within .30 m the median achieved 4.5 ms and our second estimate 6.7 ms. These are surviving events with deliberately hidden tails. They cannot tell us which actual truncated flights completed. No extrapolator met its primary requirement.

[First deletion test](geometry-test.json) · [follow-up design](arrival.md) · [near-plane tests](arrival-test.json)

## Separate simulation experiment

We built a reduced rigid-body simulator with lag, drag, randomized wind and a common feedback controller. It exposes exact state for an offline racing benchmark. Both methods choose from the same six speeds per segment. Three seeds each receive 1,440 training and 432 development episodes per arm on separate courses. Equal 24 s clocks and 50 Hz control give equal simulator interactions. Useful steps and processor operations can differ. Training uses 24 courses and selection uses 12. Held-out testing uses three new layout families with 16 courses each and three disturbances per fit and course.

| Frozen comparison | Completion | Mean score including 24 s failures |
|---|---:|---:|
| Tuned trajectory tracker | 432/432 | 9.904 s |
| Tabular Q-learning pace | 275/432 | 15.927 s |
| Tracker with duration check | 432/432 | 9.952 s |
| Learned pace with duration check | 432/432 | 11.447 s |

The original learner lost 36.34 percentage points [29.63, 43.52] and took 60.80% more penalized time [52.25, 70.04]. Even on the 275 joint finishes it lost 1.354 s [1.114, 1.588]. All three seeds lost. Completion was lowest on elevation changes at 82/144. Elongated courses had the largest time cost at +92.98%. Every failure was an aperture miss. The worst loss was 16.57 s on layout 306, seed 677, repeat 2. The learner passed the first plane about 1.51 m above center. Doubling the integration rate changed zero outcomes, with maximum successful time drift below .87 ms. Independent scalar dynamics and passage checks cover selected trajectories. [Simulation design](simulation.md) · [training and selection](development.json) · [all comparisons](scores.json)

Both original controllers missed all nine simulations on the separate source track. A short segment required a 1.98 m descent and direction reversal in .56 s at even the slowest speed. We lengthened segments whose sampled reference acceleration exceeded a fixed demand limit. The descent gained .78 s. Both controllers then finished all nine. This follow-up retained the policies and corrected all 157 unseen misses at both step sizes. It also slowed the conventional tracker and failed the requirement for both pilots to improve. The original tracker remains faster on the 48 reserved layouts. This is a small state-based learner, with 57/112 rows lacking positive signal per selected table. It does not reproduce Swift or establish anything about physical flight.

[Development diagnosis](retiming.md) · [named case replay](retime-dev.json) · [matched intervention](retime-held.json)

## What to record when storage is limited

Keep the final score and outcome in a separate log. At a cutoff .5 seconds after the sixth gate, assuming success at the last timestamp invented 29 learner finishes. Dropping incomplete pairs left zero pairs. At two seconds, dropping incomplete pairs reversed the apparent winner on layout 501. The learner looked .415 s faster on three retained pairs and was 8.183 s slower across all nine. No pooled winner reversed under these cuts. This controlled stress uses an artificial cutoff and differs from the archive rule.

Our [dynamics bound](bounds.md) covered all actual scores but narrowed the pooled interval by just 2.25% at .5 s, missing the 5% target. Try `python3.11 -B suffix.py partial.json`. The example says the earliest score is about 10.268 s, the latest is 24 s and a finish is unconfirmed.

In a retrospective follow-up, checking 242 of 432 pairs in a fixed order based on which pilot seemed faster sufficed to prove the winner at .5 s. Largest interval first took 247, file order 261 and the best possible certificate with advance knowledge took 237. At 1.5 s no checks were needed to establish the pooled direction. These costs assume a second record is available to check and unit cost per pair. The exact result applies to independent score intervals. The [proof](certificate.md) and [1,296 exhaustive small comparisons](test_certificate.py) make the distinction between a lower bound and an implementable review order testable.

## Origin and use

Original software and analyses by Osvyn Research, [MIT](LICENSE). [Cite the exact version](CITATION.cff). Elia Kaufmann's [supplementary data](https://doi.org/10.5281/zenodo.7955278) for [Kaufmann and colleagues](https://www.nature.com/articles/s41586-023-06419-4) are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We extracted time-trial counter and position fields, transformed coordinates and derived summary times. Original flights, the upstream simulator and third-party source files are excluded from this repository. The reader checks the publisher size and MD5, our [whole file and range SHA-256 values](source.json), and member CRCs.

Related work includes [Flightmare](https://arxiv.org/abs/2009.00563), [control versus RL](https://arxiv.org/abs/2310.10943), [generalization](https://arxiv.org/abs/2606.27348), [Q-learning](https://www.ece.uvic.ca/~bctill/papers/learning/Watkins_Dayan_1992.pdf) and the [LSY challenge geometry](https://github.com/learnsyslab/lsy_drone_racing). These are separate systems. Inspired by [MultiChallenge's treatment of ambiguous evaluations](https://labs.scale.com/blog/multichallenge-update), the release preserves the original calculation alongside the stricter interpretation, a counterexample and the cases that can change the answer. No affiliation or endorsement is implied.
