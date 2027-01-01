# Which missing records could change the answer?

This follow-up uses already scored races. It answers a different question from predicting arrival and does not provide fresh confirmation of the original claims.

## Fastest three-lap time

Consider a measured triple fixed and an inferred one unresolved. An unresolved entry may be absent or have a time no earlier than the last log sample, plus a nonnegative delay. Apply the 15–30 s filter to the resulting times. This is a deliberately broad **timing-only** model. It ignores physical feasibility and assumes an unlimited missing tail. Keep ties as possible winners. Report the fastest fixed entry and every unresolved entry that could tie or beat it. Give the largest delay at which each is still competitive. Use decimal times directly from the records. A recorded counter is evidence for this timer only.

If there is a fixed leader, every unresolved entry with a lower endpoint above the fixed leader is irrelevant. For every remaining unresolved entry there are two possible worlds. Drop all uncertain entries, or keep only this one at its minimum. The set of leading records changes. In the worst case all such entries need adjudication, because the all-absent answer cannot exclude the alternative until every contender has been queried. Inspecting all of them is sufficient. This is a conditional result under the stated missingness model.

## Minimum checks to verify a controller choice

A pair consists of two attempts under the same conditions. Suppose one check obtains both final scores from an independent retained log. For an unresolved pair with scores A and B in declared intervals, let L and H denote the lower and upper bounds of B minus A. A confirmed pair with difference D replaces both endpoints by D. The mean winner is established if the sum of lower endpoints is positive or the sum of upper endpoints is negative.

If the full answer is positive, a check increases the lower sum by D minus L. For a negative answer a check decreases the upper sum by H minus D. Gains are nonnegative and additive. For any fixed size, the largest gains maximize progress toward the required strict inequality by an exchange argument. Thus the first prefix of the gain-sorted list that proves the result is a shortest possible certificate. It uses the answers and is **not** a scheduling policy. The proof assumes independent interval completions and unit cost per pair. It is optimal for this verifier, not over coupled physical trajectories. Use exact integer nanoseconds, rounding interval limits outwards. Ties need all positive-width intervals resolved.

At all five cutoffs report this lower limit, deterministic file order, largest interval first, and largest potential change relative to the midpoint as a whole. For the last rule, assume the sign at the midpoint and prioritize the uncertainty on the side of the faster pilot's score that could invalidate that sign (the upper side of the faster pilot's interval). Break ties by input order. All practical orderings use only the censored records. Stop each immediately when the sign follows. Compare with the full retained ledger and verify the result on every layout as well as pooled. No claim of physical optimality or a prospective gain. Exhaustively compare to unordered subsets on small problems and reject inconsistent witnesses.
