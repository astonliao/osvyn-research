"""Sharp classwise paired Dice limits for two predictions and sets of permissible labels."""
import json
import sys
import numpy as np


def allowed(votes, classes):
    """Bit sets encode non-void votes. Axis zero is rater or annotation file."""
    if not (votes.dtype == np.uint8 and votes.ndim >= 2 and 2 <= classes <= 15 and
            np.all((votes < classes) | (votes == 255))):
        raise ValueError("expected uint8 class IDs and 255 for absent votes")
    table = np.zeros(256, dtype=np.uint16)
    table[:classes] = 1 << np.arange(classes)
    return np.bitwise_or.reduce(table[votes], axis=0)


def cells(a, b, choices, c):
    """a,b are boolean foreground masks for class c."""
    include = choices != 0
    fixed = choices == (1 << c)
    uncertain = ((choices & (1 << c)) > 0) & ~fixed
    predicted = [int(np.count_nonzero(m & include)) for m in (a, b)]
    tp = [int(np.count_nonzero(m & fixed)) for m in (a, b)]
    ids = 2*a[uncertain].astype("u1") + b[uncertain]
    return dict(predicted=predicted, true_positive=tp, required=int(fixed.sum()),
                flexible=np.bincount(ids, minlength=4).tolist())


def order(pa, pb, high):
    # Codes encode membership 00, 01, 10, 11.
    seq = [2, 3, 0, 1] if pa <= pb else [2, 0, 3, 1]
    return seq if high else seq[::-1]


def extrema(data):
    pa, pb = data["predicted"]
    ta, tb = data["true_positive"]
    g = data["required"]
    counts = data["flexible"]
    n = sum(counts)
    first = int(min(pa, pb) + g == 0)
    if first > n:
        return None
    results = []
    for high in (False, True):
        best = None
        for start in range(first, n+1, 32768):
            ks = np.arange(start, min(n+1, start+32768), dtype=np.int64)
            da = ks + g + pa
            db = ks + g + pb
            va = np.full_like(ks, ta)
            vb = np.full_like(ks, tb)
            left = ks.copy()
            for group in order(pa, pb, high):
                add = np.minimum(left, counts[group])
                if group & 2:
                    va += add
                if group & 1:
                    vb += add
                left -= add
            values = 2*va/da - 2*vb/db
            idx = int(np.argmax(values) if high else np.argmin(values))
            score = float(values[idx])
            if best is None or (score > best[0] if high else score < best[0]):
                k = int(ks[idx])
                take = [0]*4
                rest = k
                for group in order(pa, pb, high):
                    take[group] = min(rest, counts[group])
                    rest -= take[group]
                best = [score, k, take]
        results.append(best)
    return results


def witness(a, b, choices, c, endpoint):
    fixed = choices == (1 << c)
    uncertain = ((choices & (1 << c)) > 0) & ~fixed
    y = fixed.copy()
    for group, count in enumerate(endpoint[2]):
        eligible = uncertain & (a == bool(group & 2)) & (b == bool(group & 1))
        ix = np.flatnonzero(eligible)[:count]
        if len(ix) != count:
            raise ValueError("infeasible assignment")
        y.flat[ix] = True
    include = choices != 0
    y = y[include]
    def dice(x):
        x = x[include]
        return float(2*np.sum(x & y)/(np.sum(x) + np.sum(y)))
    diff = dice(a) - dice(b)
    if abs(diff-endpoint[0]) > 1e-12:
        raise ValueError("witness does not attain endpoint")
    return diff


def compare(a, b, choices, c):
    left, right = a == c, b == c
    data = cells(left, right, choices, c)
    ends = extrema(data)
    if ends is None:
        return dict(counts=data, endpoints=None)
    for end in ends:
        witness(left, right, choices, c, end)
    # Optimize each mask independently over the same feasible k range.
    # Positive predictions are used first at the maximum and last at the minimum.
    pa, pb = data["predicted"]
    g = data["required"]
    first = int(min(pa, pb) + g == 0)
    n = sum(data["flexible"])
    def single(mask, p, tp):
        positive = sum(v for j, v in enumerate(data["flexible"]) if j & mask)
        low_k = max(first, n-positive)
        high_k = max(first, positive)
        return (2*(tp + max(0, low_k - n + positive))/(p+g+low_k),
                2*(tp + min(positive, high_k))/(p+g+high_k))
    x, y = single(2, pa, data["true_positive"][0]), single(1, pb, data["true_positive"][1])
    naive = [x[0]-y[1], x[1]-y[0]]
    if ends[0][0] < naive[0]-1e-12 or ends[1][0] > naive[1]+1e-12:
        raise ValueError("paired envelope outside independent envelope")
    return dict(counts=data, endpoints=ends, independent=naive, excludes_joint_empty=bool(first))


def audit(a, b, votes, classes):
    choices = allowed(votes, classes)
    if not all(m.shape == choices.shape and m.dtype == np.uint8 and np.all(m < classes) for m in (a, b)):
        raise ValueError("unaligned or invalid predictions")
    return [compare(a, b, choices, c) for c in range(classes)]


if __name__ == "__main__":
    if sys.argv[1:] == ["--example"]:
        a = np.array([0, 1, 1, 0], dtype="u1")
        b = np.array([0, 0, 1, 1], dtype="u1")
        votes = np.array([[0, 1, 1, 0], [0, 0, 1, 1]], dtype="u1")
        result = audit(a, b, votes, 2)
    else:
        with np.load(sys.argv[1], allow_pickle=False) as f:
            result = audit(f["a"], f["b"], f["votes"], int(sys.argv[2]))
    print(json.dumps(result, sort_keys=True))
