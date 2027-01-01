"""Alternative event counting and ratio endpoints. Does not optimize with the paired solver."""
from collections import Counter
from fractions import Fraction
import hashlib
import numpy as np
from source import require


def brute_counts(mask, pred):
    x = mask.flatten().tolist()
    y = pred.flatten().tolist()
    table = Counter((i, j) for i, j in zip(x, y) if i < 4)
    return [[table[(i, j)] for j in range(4)] for i in range(4)]


def compute(data, k, high):
    a, b = data["predicted"]
    p, q = data["true_positive"]
    da, db = a+data["required"]+k, b+data["required"]+k
    # Sort integer gains after multiplying the paired objective by both denominators.
    z = sorted([(db*(i//2)-da*(i % 2), i) for i in range(4)], reverse=high)
    remaining = k
    for _, i in z:
        amount = min(remaining, data["flexible"][i])
        p += amount*(i//2)
        q += amount*(i % 2)
        remaining -= amount
    require(remaining == 0, "infeasible")
    return Fraction(2*p, da)-Fraction(2*q, db)


def confirm(report, masks, raw, preds):
    selected = ["local", report["control"]]
    for a in selected:
        require(hashlib.sha256(preds[a].tobytes()).hexdigest() == report["prediction_hashes"][a],
                "prediction mismatch")
        for j, target in enumerate(masks):
            matrix = brute_counts(target, preds[a])
            result = report["agreement"][j]["models"][a]
            require(matrix == result["confusion"], "count mismatch")
            for i in range(4):
                den = sum(matrix[i])+sum(r[i] for r in matrix)
                require(result["dice"][i] == (2*matrix[i][i]/den if den else None), "Dice mismatch")
    valid = raw.min(axis=0) < 255
    repeated = np.where(raw == 255, -1, raw.astype("i2")).max(axis=0)
    mixed = valid & (raw.min(axis=0) != repeated)
    require(int(mixed.sum()) == report["raw"]["ambiguous"], "ambiguity mismatch")
    for j, r in enumerate(report["raw"]["paired"]):
        fixed = (repeated == j) & ~mixed
        free = np.any(raw == j, axis=0) & mixed
        yes = [preds[a] == j for a in selected]
        groups = [int(np.sum(free & (yes[0] == (i//2)) & (yes[1] == (i % 2)))) for i in range(4)]
        alt = dict(predicted=[int(np.sum(p & valid)) for p in yes],
                   true_positive=[int(np.sum(p & fixed)) for p in yes],
                   required=int(fixed.sum()), flexible=groups)
        require(alt == r["counts"], "vote mismatch")
        if r["endpoints"]:
            for high in [False, True]:
                end = r["endpoints"][int(high)]
                score = compute(alt, end[1], high)
                require(abs(float(score)-end[0]) <= 1e-12, "ratio mismatch")
                for k in range(int(r["excludes_joint_empty"]), sum(groups)+1):
                    other = compute(alt, k, high)
                    require(other <= score if high else other >= score, "non-extreme result")
    print("Independent counts and rational endpoints agree.")


def verify(cache, fitted):
    import network
    import pipeline
    import source
    report = pipeline.read(fitted/"test.json")
    setup = pipeline.read(fitted/"development.json")
    rows, data = source.arrays(cache, {"test"})
    ids = sorted(data)
    raw = np.full((4, len(ids), source.SIDE, source.SIDE), 255, dtype="u1")
    for i, idx in enumerate(ids):
        for j, a in data[idx].items():
            if j >= 4:
                raw[j-4, i] = a
    network.setup()
    pred = network.predictions(fitted, setup, pipeline.stack(data, ids, 0))
    masks = [pipeline.stack(data, ids, k) for k in (1, 2, 3)]
    confirm(report, masks, raw, pred)
    return [rows[i] for i in ids], pipeline.stack(data, ids, 0), masks, raw, pred
