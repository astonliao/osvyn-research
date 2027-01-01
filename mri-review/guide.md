# Certifying a paired decision on your own masks

The inputs are two **fixed** predictions A and B and a reference mask per case. All three must already be aligned in the same space. Both predictions must use the intended target codes. Background is 0. Codes 1, 2 and 3 are foreground. Whole includes all three, core includes 2 and 3, and the smallest region is 3. Each case has its own possible conversion of reference codes. No voxel can be added or removed. Do not use these guarantees for shifted masks, incompatible anatomy, missing annotations, mixed keys within a case or an unverified prediction vocabulary.

### Try the tie

In the study environment run `python3 -B certificate.py --example --swap-only`. Three artificial cases give B an apparent lead of 0.55556. Allowing a switch between 2 and 3 permits a tie. The three contributions to the unaveraged paired gap in that world are −1/3, −1/3 and +2/3. One check is enough **if** it confirms the first mask uses the original convention. Run again with `--verified 0` to see the new bound. An answer that differs should change the reference before you mark it verified.

### Use local grids

Save your arrays in a trusted directory. Use integer codes in [0,3], identical shapes with case as the first axis, no padding counted as real voxels and no object arrays. This small example also exercises the batch interface.

```python
import numpy as np
from certificate import example
a, b, reference = example()
np.savez("local.npz", a=a, b=b, reference=reference, batches=np.array([0, 0, 1]))
```

Run `python3 -B certificate.py --masks local.npz`. All six foreground permutations are possible by default. Add `--swap-only` if only 2 and 3 are in doubt. All positions are zero-based. The result includes the average gap B minus A, its attainable range and the following decisions.

* **certified_now** requires one model to win strictly for every remaining interpretation.
* **verify** gives the shortest list of checks that would establish the current lead if the checked masks are correctly coded. **minimum_to_certify** is its length. If the first check finds a swap, apply that verified correction to the affected reference, pass its index via `--verified`, and recompute before choosing the next check.
* **erase** gives a smallest set of changes capable of removing a strict lead. Each pair identifies a case and a row in **order_indices**. A row [1,3,2] reads incoming 1 as 1, 2 as 3 and 3 as 2. Use the original array as the index into [0,1,3,2] to apply that mapping once. If no change can erase the lead, **minimum_to_erase** is null. A nominal tie has no strict lead to certify.

### Why the minimum is exact

For each case, re-evaluate A and B under the same allowed conversion and compute the difference of their three-region mean Dice. Cases receive equal weights, with both-empty Dice one. Independent choices make the global lower and upper endpoints the means of the corresponding case endpoints. This would fail for pooled Dice.

Orient the scores toward the apparent winner. Write each case's original margin as d and worst permissible margin as w. A confirming review replaces w by d, so its contribution to the guaranteed sum rises by exactly d − w. The largest possible rise after k confirmations is the sum of the k greatest such gains. Swapping any selected gain for a greater unselected one cannot decrease the sum. The first positive guaranteed sum therefore gives the minimum k. Starting at the nominal sum and subtracting the same gains in order proves how few substitutions can bring the sum to zero or below. All decisions use exact rational or integer arithmetic. Display decimals are rounded. An independent [dynamic program](recheck.py) checks every cardinality from Boolean grids.

### When one verified export key covers several cases

A trustworthy source-to-export record can be more valuable than mask inspection. Verify the key and coverage once if a single process demonstrably controls every conversion. Otherwise, for one to five known homogeneous groups run `python3 -B batches.py local.npz`. The vector **batches** must contain one integer index per case starting at 0 with no gaps. Pass `--confirmed 0=132` after verifying **all** files in batch 0 use that conversion. Do not preconvert these files in this mode. Choose `--prior uniform` to give every key equal probability. The default assigns 90% to identity and 2% to each alternative, solely as a scenario. Both compute a policy with minimum expected checks, and both require a conclusive answer regardless of probabilities.

If matching provenance cannot be established, use independent cases. Contradictory answers must split an import before reuse. [Batch experiment](batches.md) explains the exact decision tree and [tests](test_extra.py) show how a single mixed batch defeats the grouping assumption. A one-voxel addition outside the allowed family can also reverse a certified lead. Exhausting possible renamings cannot reveal such an edit.
