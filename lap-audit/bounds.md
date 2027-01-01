# What can a truncated score prove?

The scoring rule charges the actual finish time for a completed lap and 24 seconds for any failure. For a recording that ends at time t with one gate left and no terminal event, [t,24] is a safe but weak score interval. A short file ending near a gate does not establish that the vehicle finished.

## A bound for this simulator

Let q be the closest point of the **closed** final aperture to current position p. Its distance d is a lower bound even though the actual rule excludes the edges. For d positive use the unit vector along q minus p. Every point of the aperture requires at least d of progress along that vector, by the closest-point property of a convex square. Write s for the signed velocity along it.

In the simulator speed at step boundaries is at most 50, wind norm below 3, thrust at most 25, gravity 9.81 and linear drag coefficient at most .20. The first acceleration norm is below 46. A midpoint velocity differs by at most .005 × 46 / 2, and midpoint thrust remains in range because the motor step is a convex combination. The acceleration at the midpoint is still below 46. These are simulator limits and the program stops on a speed violation.

At each step of size h, velocity can increase along the direction by at most 46h. The position update uses midpoint velocity, so summing the displacements at boundaries gives the upper envelope

```
progress(τ) ≤ s τ + 46 τ² / 2
```

Linear interpolation of the two simulated positions can exceed this parabola by at most 46h²/8 between adjacent steps. Take away that amount at h = .005 plus a numerical allowance from d. If the result is positive, the positive quadratic root gives a conservative earliest arrival. Add the elapsed time and cap at 24. Otherwise use t. Retain 24 as the upper limit because a failed attempt is possible under this information model. This is an outer bound. It need not be attainable. No sensor error or outside flight dynamics are covered.

## Comparing pilots

For each row the difference lies between the learner's low minus the tracker's high and the learner's high minus the tracker's low. Average both endpoints over the identical set of attempts. Report a lower-time winner only if the entire interval is on one side of zero. An interval spanning zero means this test cannot certify the sign. No probability or statistical confidence is assigned to this interval. Pairs with known terminal events are points and remain in the denominator.

An exact terminal-event ledger is preferable whenever available. A run that reaches the end of a file, a run that reaches the final gate and a run that reaches the time limit have three different meanings.
