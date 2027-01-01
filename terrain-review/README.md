# A terrain model can improve overall while losing big rocks

Osvyn Research · [Compare your own masks](limits.md) · [Frozen experiment](protocol.md) · [Unrounded scores](reference.json) · [Data and rights](sources.md)

A review lead has to decide whether a proposed segmentation change transfers to different rovers. We trained six networks on Curiosity, selected a control on later Curiosity observations and evaluated all 204 held-out Spirit and Opportunity images in the AI4Mars 0.6 MER test folder.

Adding local contrast raised the average Dice score from **0.464 to 0.568**. Big-rock Dice fell from **0.098 to 0.039**. The change **failed** the required class limit. Even allowing every disputed pixel to take any recorded label, we could not reverse that loss. These two runs per method provide limited evidence about training variability. No navigation recommendation.

## Check a disputed comparison

[The standalone tool](bounds.py) accepts two aligned segmentations and a stack of recorded annotations. With NumPy 2.0.2, run `python3 -B bounds.py --example`. The four-pixel example has an attainable gap from −0.5 to +0.5. The [guide](limits.md) explains the input, assumptions and proof.

An overly conservative analysis gives each model its own most favorable annotation. Our tool forces both to face the same choice at each disputed pixel. On the raw MER annotations 1,382,207 sampled pixels had a vote, including **243,879** with conflicting labels. The table gives attainable ranges of the local model's Dice minus the control's Dice.

| Class | Separate best and worst assignments | Same assignment for both |
| --- | ---: | ---: |
| Soil | −0.069 to +0.294 | **+0.040 to +0.188** |
| Bedrock | −0.006 to +0.202 | **+0.069 to +0.129** |
| Sand | −0.048 to +0.370 | **+0.093 to +0.245** |
| Big rock | −0.144 to −0.034 | **−0.113 to −0.067** |

The separate ranges leave three winners uncertain. The paired ranges resolve all four here. We explicitly sought a reversal and found none for these predictions and recorded choices. These are class-specific limits on a fixed collection, separate from the confidence intervals below. They cannot correct shared human errors or be summed into an exact macro interval. The raw vote union also differs from the pixels counted in the primary score.

[The checker](recheck.py) reconstructs the counts, scans all feasible counts of flexible positives with rational arithmetic and checks that the reported extrema are attainable. The [tests](test.py) also exhaust 1,728 small binary configurations.

## Frozen comparison

The source contains 16,064 Curiosity crowd training frames and 322 Curiosity expert frames. No identical frame key crossed those sets. **171 of 322** expert frames shared a recorded site and drive pair with at least one training frame. A shared motion counter alone cannot prove identical pixels or an inflated score. We evaluated on different rovers.

We trained on 384 frames from 69 recorded motions. Development used 96 later frames from 17 disjoint motions, separated by 8,079,184 spacecraft clock seconds. We compared global intensity scaling, scaling within each frame and within-frame scaling paired with a 9×9 local contrast channel. The ordinary models duplicate their intensity channel to match size. Each arm used two 57,140-parameter encoder-decoders with matched initialization, order, whole-batch flips, class weights, optimizer and 12 training epochs. The comparison uses mean probabilities. See [network](network.py) and [sampling rules](sources.md).

| Method | Development | MER minimum one | MER minimum two | MER minimum three |
| --- | ---: | ---: | ---: | ---: |
| Majority class | 0.128 | 0.094 | 0.094 | 0.107 |
| Global scaling | 0.452 | 0.372 | 0.367 | 0.356 |
| Frame scaling | 0.461 | 0.455 | 0.464 | 0.497 |
| Frame and local contrast | 0.483 | 0.543 | 0.568 | 0.603 |
| Counted pixels | | 1,138,328 | 899,115 | 490,001 |

The development winner among the ordinary methods was frame scaling. On the primary minimum-two support the gap of +0.104 had a 95% paired percentile interval of +0.069 to +0.139 over 2,000 resamples of 40 rover-day groups within vehicle. Using the 51 vehicle and motion groups instead gave +0.069 to +0.141. These intervals condition on the fitted networks. The local method averaged 0.548 versus 0.488 on 141 Opportunity images and 0.476 versus 0.335 on 63 Spirit images. Its worst rover and class was big rock on Opportunity at 0.038. On Spirit, bedrock Dice was only 0.172.

Dice equals twice true positives divided by predicted plus reference positive counts. Pool by class before taking the unweighted mean across defined classes. A class missing on both sides is undefined. One-sided emptiness scores zero. The primary mask left 980,949 pixels unscored, including four completely empty frames. No frame was dropped.

| Primary class | Local | Frame | Difference |
| --- | ---: | ---: | ---: |
| Soil | 0.727 | 0.558 | +0.169 |
| Bedrock | 0.729 | 0.604 | +0.125 |
| Sand | 0.779 | 0.597 | +0.182 |
| Big rock | 0.039 | 0.098 | −0.059 |

Of 6,601 counted big-rock pixels the proposed method recovered only 281 versus 756. It also made 7,438 false big-rock calls versus 8,024. Fewer false calls did not compensate for the missed pixels. Seed 31 alone scored zero on this class. The global control's seed 31 reached 0.256. The two local seeds scored 0.417 and 0.514 overall versus 0.404 and 0.394 for the two frame seeds. An ensemble average hides substantial variation.

The largest drop in correct pixel count occurred on Opportunity sol 1127, frame 1n228235084eff8100p1962l0m1. All 8,021 counted pixels were soil. The local method called 6,425 of them sand, leaving 937 correct versus 4,226. The local viewer includes the largest gains and losses for each rover.

## What changed when the reference changed?

With the predictions held fixed, the local score rose by 0.0595 between the loosest and strictest masks. Restrict both to their 489,950 common sampled pixels and the difference becomes zero. The stricter support dropped 648,378 sampled pixels and added 51. None of the shared labels changed.

Those 51 extra pixels triggered a [separate investigation](followup.md). Reconstructing the merges over all **213,909,504 native image positions** from 559 raw entries showed 6,028 exceptions, all on Spirit frame 2n130899732eff1100p1901l0m1. This was the only frame with four raw entries. Requiring agreement of all nonmissing entries reproduced the two lower thresholds exactly. For minimum three, accepting any three matching entries reproduced the published mask everywhere. This is an explanation consistent with the files, without evidence of which implementation the authors ran.

Requiring unanimity would change the local score from 0.602854 to 0.602890 on the strict comparison. We retain the original scores and recommend explicitly naming the threshold, checking nesting and comparing identical support. The actual effect here is tiny. [Native audit](native.py) · [Verified counts](native.json).

## Reproduce

Use a clean CPython 3.9.6 environment and command-line curl. We tested on Apple silicon, CPU only. From this folder install `python3 -m pip install -r requirements.txt` and run **`python3 -B reproduce.py trial`**. Use a new destination. The reader requests about 260 MB in byte ranges, plus another small native label pass. If a transfer fails, supply a new output directory and the old inputs folder as a second argument to reuse verified ranges.

The command runs tests, reads real images and labels, trains six networks, checks exact results, recomputes bounds, writes a self-contained **trial/view.html**, and audits the 1,171 full-size annotation files. A different numerical stack or changed source may fail exact comparison. This is an internal reproduction. The viewer uses resized examples from [AI4Mars](https://doi.org/10.5281/zenodo.15995036), credited to Swan, Ono and Atha, NASA/JPL-Caltech, CC BY 4.0.

The evaluation adopts the [SEAL](https://scale.com/blog/leaderboard) principle of specifying comparison conditions and [counterexample testing](https://deepmind.google/blog/identifying-and-eliminating-bugs-in-learned-predictive-models/). The result applies to the stated sample, masks and architectures. It establishes neither real-world driving performance nor superiority over other systems.

### Recover from interrupted downloads

In our signed-out replay the archive returned HTTP failures at batches 45, 61 and 63. Waiting and resuming from the last verified file recovered them. If transfers are unreliable, prepare the selected inputs first.

```sh
python3 -B prefetch.py rover-cache
python3 -B reproduce.py trial rover-cache
```

The [optional helper](prefetch.py) adds waits of 90, 180 and 300 seconds if curl exhausts its own retries. It reads the existing batches and checks the full selected digest. It stops immediately on an integrity mismatch. Use a fresh cache if its contents are damaged. The full-resolution check fetches the original masks separately. If that download alone fails after training, use `python3 -B prefetch.py --native trial rover-cache` to verify the stored models and write trial/native-retry.json without refitting. The output path must be unused. To test the retry behavior locally run `python3 -B test_retry.py`.
