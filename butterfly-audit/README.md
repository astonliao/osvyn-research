# Can a second photograph hide the first?

Osvyn Research · [Try a small proof offline](certificate.md) · [Study design](protocol.md) · [Data and credit](sources.md)

A reviewer is checking the sources of image edits. File A is the closest match. Now a second file of the same object arrives. Should A become less suspicious?

In one held-out request the distance to A stayed **0.342**. The next distance changed from 0.622 to 0.345. A common rule divides the first distance by the second and prioritizes small ratios. The score went from 0.549 to 0.992. The correct suggestion lost its review slot. Using the next **different record** as the comparison put the score at 0.567 and restored it. See row 30 of the locally reproduced registered comparison, Smithsonian Education record EO24618-DSP. Row 288 shows the opposite queue outcome. A change in other rows can also move the cutoff.

This happened after allowing small shifts and excluding an edge strip. **Our initial prediction failed on the original images.** The distinction matters if a pipeline changes how it handles rulers, borders or alignment.

## What to check in a review system

Measure how the list changes when existing sources receive alternate views. Keep the query images, original gallery, review budget and distance implementation fixed. Count correct links lost and gained. If the two nearest files can represent the same source, compare to a different record, a broader neighborhood and plain distance. A large improvement over a fragile rule alone is a poor reason to switch.

We provide a [verifier](proof.py) that checks an exact review set from ordered triples and a partial list of trusted source relationships. It also works independently of this diffusion model. See the [input format, assumptions and minimality argument](certificate.md). The object-aware ratio comes from prior work by Lowe.

## Controlled finding

We trained two 41,835-parameter diffusion U-Nets on 149 Smithsonian butterfly images. We made 792 edits of 33 held-out records with 25 scientific names, two training seeds, three strengths and four noise draws. For each edit the true source was available once and deliberately removed once. Each rule reviewed 792 of the 1,584 requests. A success requires the proposed record to match the actual source. A correct rejection earns no credit. The halves are paired contexts of the same probes.

| Structural distance on the same 792 edits | Numbered files only, two-file rule | Add 41 alternates, two-file rule | Grouped | Next five mean | Absolute |
|---|---:|---:|---:|---:|---:|
| Original full frame | 547 | 547 | 547 | 536 | 531 |
| Drop left edge | 533 | 533 | 533 | 532 | 518 |
| Drop left, allow shifts | 527 | 527 | 527 | 527 | 514 |
| Drop right edge | 513 | 512 | 512 | 525 | 514 |
| Drop right, allow shifts | 507 | **378** | **504** | 502 | 501 |

The last three columns all use the expanded gallery. The original full-frame RGB comparison yielded 570 with either ratio. In this experiment **keeping the full frame** was a much stronger alternative than changing how the cropped images were ranked. No recommendation to crop or change a working full-frame system follows.

### Why the answers changed

The [development trial](dev.json) had no same-record runner-ups on the original structural measure. Inspecting development images showed a ruler towards the right and sideways shifts between files. We froze a [separate follow-up](alignment.md) before scoring the reserved names. It drops eight columns on either side of a 36-pixel-wide image, with either no search or nine integer positions. Comparing opposite strips uses equal work. A search costs nine distance evaluations per candidate. Cropping may remove other content too.

With search and the right strip excluded, the nearest two files belonged to the same record on **532 of 792** in-scope probes. That compares to 214 with the opposite strip excluded and 8 without search on the right. Compared with adding no alternates, the number of correct links fell by 16.29 per 100 reviews, paired 95% interval −22.02 to −11.11. The nearest-record ceiling actually increased from 590 to 597.

- The two-file list lost 149 correct suggestions and gained 20. On 107 losses the nearest file was unchanged and another view became runner-up. Grouping restored 104 of those 107.
- Grouping gained 147 correct reviews and lost 21 relative to the two-file list. Net gain per 100 was 15.91 [10.78, 21.64]. The worst scientific-name change was −16.67 for Speyeria atlantis. Of the grouped rule's 792 decisions, 272 chased absent sources and 16 picked a wrong record despite source availability.
- The grouped advantage was just 0.25 [−1.35, 1.84] over the next-five rule and 0.38 [−2.23, 3.54] over absolute distance. **The stronger adoption gate failed.** The next-five rule does not require source grouping.
- [Different real photographs](transfer.md) of those 33 records gave 21 correct before and after gallery growth on the original two-file measure. The registered right-strip diagnostic fell from 18 to 12, a change of −18.18 [−40.74, −5.26] per 100. Grouping reached 19, the next-five rule 20. The same specimens appear in both tests. This is a small within-collection transfer.

Intervals rerank 5,000 joint bootstrap resamples by scientific name. They condition on the gallery and fitted models. Neither 792 probes nor 1,584 contexts are independent specimens. The edit starts from a known photograph. Source use here has a controlled answer. Visual similarity of an unconditional sample cannot establish memorization. We also generated 64 samples from pure noise. They have coarse silhouettes and noisy markings. The original structural two-file cutoff flagged five, with no source verdict assigned.

## What the verifier contributes

For the shifted right-strip experiment, proving the exact grouped set at a common cutoff required **35 relationship statements**. There were 122 distinct eligible first/second pairs. A custodian prepared to attest that an entire list was complete could instead publish all 41 positive pairs. The smaller proof saved only six against that stronger baseline. It requires truthful, authenticated answers and at most one alternate per original. In the full-frame structural experiment no ambiguous pair needed checking. The real-photo shifted trial needed 19 of 36, missing the half-cost target.

The verifier considers every permitted completion of the stated links. It does not validate the distances, the custodian's honesty or the generator. The optimizer can take exponential time. Small-instance tests compare it with full enumeration on 420 cases. No privacy guarantee follows.

## Reproduce

The strict reference uses CPython 3.9.6 on Apple silicon, CPU, one thread and [pinned dependencies](requirements.txt). Use an isolated environment. Other builds may differ numerically. No network weights are supplied. The command requires public Smithsonian access, checks the collection records, downloads 304 small CC0 renditions and stops on a digest or rights change. Use an empty output location.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B -Werror reproduce.py images result
```

Open `result/inspect.html` for the original comparison and `result/registered.html` for the follow-up. Both work offline. Reuse the verified cache with `--offline` and a new output directory. That mode skips the live rights check. For a tiny example without training or downloads follow [the certificate guide](certificate.md).

The command retrains both networks, regenerates the samples, checks all 16 main rankings and separately reconstructs 192 complete distance rows per partition, then compares all reports exactly. Inspect [fit](fit.json), [development](dev.json), [reserved](test.json), [real photographs](other-test.json), [registration](alignment-test.json), [frozen measures](design.md) and [limitations on the population](sources.md). In full reports a subgroup triple gives correct reviewed, total reviewed and positive opportunities. Differences are percentage points with lower and upper limits. [MIT](LICENSE) applies to the original code.

### Reader correction

The first public online replay stopped on shard 45 because two media entries outside the selected families had external identifiers and no local media name. The corrected reader filters unrelated families before interpreting their media. It still requires every selected ID, CC0 declaration and pinned byte digest. No model, population, comparison or reported score changed. Use this revision for downloads.
