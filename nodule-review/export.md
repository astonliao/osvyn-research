# A score export that retains the review decision

Before any fitted model or outcome. Test the two-digit round trip against integer ranks on the registered CT comparison. Include saving in single and half precision as practical alternatives. A rank encodes ordering, not an absolute probability. Do not use the result for a calibrated threshold or for pooling independently transformed folds.

For each scan apply the specified strict 100-mark limit **before** replacing scores. A strict cap can keep fewer than 100 if several entries share the 101st score. Reserve zero for erased entries and give retained scores consecutive positive integer ranks across the whole evaluation cohort. Lower scores have lower ranks, ties share one rank. Retain the original candidate slots. If an evaluator scores every slot, omit zeros first. Applying a fresh cap to an already filtered list cannot remove further entries. The discarded data cannot affect the specified capped evaluation.

The ordered list of score groups remains identical, as do the matched marks and the decision for each threshold position. The same argument applies after resampling scans with replacement. This remains true if the reference labels are later revised. Among shared integer codes that can represent all ties and strict inequalities on the retained set plus the reserved absence code, U distinct scores require at least U+1 symbols. An injective order-preserving coding into exactly that many symbols attains the minimum. This is a statement about code width, not an optimal file compressor.

## What if the consumer cannot omit zero entries?

For n greater than 100, a positive output for each previously retained mark and zero otherwise still rejects every discarded mark. The 101st score is zero. For n no greater than 100 all marks are present. This provides a direct dense submission to a strict-cap evaluator, even when all marks were tied. An evaluator with a different cap, threshold or tie convention needs a separate check.

## A separate question for one trusted evaluation

If a curator needs only the **same sets of accepted marks** at the seven requested operating points for already reviewed annotations, every distinct accepted set is a prefix of the same score order. Keep a boundary immediately after the last accepted score group for each nonempty, nonfull prefix. These boundaries are necessary to separate accepted and rejected marks. They are sufficient for representing those sets. A coarsened threshold sweep on the fixed labels cannot attain a better feasible prefix than the full sweep. The original largest feasible prefixes remain, so all seven decisions agree. Check the missing-boundary counterexample at each cut. This minimal partition is specific to the current labels and evaluation sample. It cannot be used to train a model, tune a threshold, certify resampling or reconstruct probabilities. Use full rank export for those evaluation changes that depend only on order.

Record raw and compressed payload sizes for the common mark positions, actual sensitivity differences on re-import, number of necessary boundaries, exact equality of the selected mark sets and a counterexample to reusing a label-dependent partition. Test against literal subset enumeration on small cases. Do not compare adoption cost or network sizes using a count of distinct numbers alone.
