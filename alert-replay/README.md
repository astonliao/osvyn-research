# Alert Replay

**Osvyn Research** · v1.0.0 · For engineers measuring alert fatigue when readings disappear.

A sensor alert stays active for a minute, disappears while a reading is missing and then returns. Should the console send a second page? This experiment uses archived spacecraft prediction spans and inserts **simulated reporting gaps**. It measures the effects of grouping on an evaluator. It cannot demonstrate a better detector or fewer pages on a live mission.

### Reproduce

CPython 3.11.15, standard library only. From this directory run the held-out evaluation offline with one command.

```sh
python3.11 -I -B run.py
```

Run `python3.11 -I -B test.py` for the counterexamples. For your own artificial data use `group([0, 2], {1}, 'missing')` in [score.py](score.py). It returns one alert containing observations 0 and 2. With an empty missing set it returns two alerts. No evidence at 1 is invented. The evaluator accepts sorted inclusive incident intervals and chronological alert groups.

### Results

We developed on 27 MSL channels and reserved 53 SMAP channels for evaluation. SMAP exposure is 413,837 nominal one-minute slots with 67 reference events. Five different phases of dropping one report every 31 slots give 335 incident trials. Phases reuse the same data. Each policy detected the same 300 of 335 events (89.55%) at the same time. Mean delay to first overlapping evidence was 116.63 minutes. Worst delay was 3,311 minutes. Delays are conditional on detection.

| Grouping under simulated loss | Zero-overlap false alerts per channel-day | Unmatched pages per channel-day including repeats |
| --- | ---: | ---: |
| Page on every new run | 0.837 | 2.220 |
| Always bridge one missing or negative slot | 0.042 | 0.084 |
| Bridge only a known missing slot | 0.042 | 0.084 |

Bridging known gaps saved 2.136 unmatched pages per nominal channel-day against paging on every run (paired 95% channel bootstrap interval 1.772–2.554). The 3,190 unmatched baseline pages included 1,202 with zero overlap and 1,988 repeats. Both alternatives left 60 of each. The simple unconditional bridge tied on this archive. With no inserted gaps all policies detected 60/67, averaged 116.6 minutes of delay, and produced 12 false alerts and 12 repeats (0.084 combined per day).

**Failure case.** If observations 0 and 2 represent distinct incidents and slot 1 is missing, either bridge can swallow the second incident. If slot 1 is a confirmed negative, the missing-only policy preserves both. Do not infer that merging is safe elsewhere. All policies miss seven clean events. A channel-day here means 1,440 bucket positions. It does not establish elapsed mission time or independent channels.

### Audit trail

[Protocol](protocol.md) · [Results](results.json) · [Hundman et al.](https://arxiv.org/abs/1802.04431) · [Telemanom results](https://github.com/khundman/telemanom/tree/2e6c5b6c3558e7835601519b7bdef37c649bdbdc/results) · [Sampling and duplicate channel discussion](https://github.com/khundman/telemanom/issues/8)

[Source converter](source.py) rebases inclusive spans to the prediction window after 250 context and before 10 lookahead slots. Ten reference intervals were clipped and none entirely outside. Both P-2 rows were excluded to avoid ambiguity over two records for one channel. TP and FP lists were pooled, then rescored without the supplied classification. Only reported spans are recoverable. Optional network audit with curl is `python3.11 -I -B source.py | cmp - events.json`. MSL intervals vary in duration, so the development run uses only sample units. To reproduce it, run `python3.11 -I -B source.py --dev > msl.json && python3.11 -I -B run.py msl.json`. Positional files are treated as development data with rates per 1,000 slots.

Original code under MIT. Derived interval data retain the Caltech terms in [LICENSE](LICENSE). Credit Osvyn Research, the upstream authors and the release commit. No endorsement implied. Inspired by [@byswergiu](https://www.instagram.com/reel/DfkkR1ctJZ0/).
