# Why the same labels must be used for both models

Imagine two identical segmenters. A reviewer gives the first one the most generous possible reading of an ambiguous boundary and the second the harshest. The two scores can now differ even though both masks are identical. A paired check must always return zero here.

We compare two predictions A and B for a single class. Ignore pixels without any recorded class. Of the remaining pixels, some must be positive because the only recorded class is the one being scored. Some cannot be positive because the class was never recorded there. The flexible pixels have both the target and at least one other class among the recorded choices.

Write p and q for positive predictions on that fixed support, g for mandatory positives, a and b for hits on those positives. Suppose k flexible pixels become positive. The denominators for Dice are now fixed. For a flexible pixel, let u and v be 1 if predicted positive by A and B respectively, 0 otherwise. Choosing it adds

    2u/(p+g+k) − 2v/(q+g+k)

to the paired difference. Start from 2a/(p+g+k) − 2b/(q+g+k). For the maximum, fill the k places with the largest contributions. Swapping any selected smaller contribution with an unselected larger one always improves the result. Four bins suffice. Pixels predicted by A alone come first, and those predicted by B alone last. Shared positives come before shared negatives exactly when p ≤ q, allowing ties. Reverse this order for the minimum.

Enumerate k from zero to the total flexible count. Skip a k only when one of the two Dice denominators is zero, since that comparison is undefined. Report undefined if no k remains. Record the number taken from each bin. Picking exactly those many pixels per bin constructs a legal endpoint. Where the target is not selected one of the other recorded classes is available. The [implementation](bounds.py) checks both witnesses. [An independent check](recheck.py) sorts integer contributions and compares exact rational differences over all k.

## What is measured

This is a deterministic sensitivity analysis conditional on the available annotations. It permits arbitrary pixel-level combinations of recorded classes. These can be physically implausible. It cannot test a class no annotator chose, account for correlated human mistakes or estimate a calibrated probability. Different classes may require incompatible choices. A class reversal is not a macro reversal. The bootstrap analyzes a different question about resampling rover-days.

The broader independent interval maximizes one Dice score and minimizes the other separately. For one segmenter the maximum occurs by taking all eligible hits and no extra misses. The minimum takes all eligible misses and no extra hits. Both calculations use the same allowed k range. Subtracting these separate scores ignores their common reference. It can exaggerate uncertainty.

## Your masks

Install the pinned dependencies or just NumPy 2.0.2 to run [bounds.py](bounds.py). Try `python3 -B bounds.py --example`. Each of two predictions wins under one allowed interpretation. For either class, the gap ranges from −0.5 to +0.5.

Save an NPZ file with uint8 arrays named a, b and votes. Predictions must be complete and aligned with class numbers 0 through C−1. Votes have one extra leading dimension for the annotations. Use 255 for missing pixels. With four classes run `python3 -B bounds.py comparison.npz 4`. The tool accepts 2 to 15 classes and runs locally. Output order follows class number. Each endpoint contains the difference, k and four selected counts in order 00, 01, 10, 11. Prediction A is the first bit. An absent endpoint means no defined comparison.

Verify source alignment and label meaning separately. This tool cannot recover spatial offsets, class permutations or missing files.
