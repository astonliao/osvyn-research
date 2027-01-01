"""Certify a paired case-mean Dice comparison under case-level codebook permutations."""
import argparse
from fractions import Fraction
import itertools
import json
import math

import numpy as np

ORDERS = tuple(itertools.permutations((1,2,3)))


def validate(a, b, ref):
    for x in (a,b,ref):
        if x.ndim < 2 or x.shape != ref.shape or x.dtype.kind not in "ui" or not x.size:
            raise ValueError("expected nonempty aligned integer arrays by case")
        if x.min() < 0 or x.max() > 3:
            raise ValueError("unexpected code")


def paired_counts(a, b, ref):
    validate(a,b,ref)
    def cross(pred, y):
        return np.bincount((4*pred.astype(np.int64) + y.astype(np.int64)).ravel(),
                           minlength=16).reshape(4,4)
    return [(cross(x,y),cross(z,y)) for x,z,y in zip(a,b,ref)]


def ratio(tp, den):
    return Fraction(2*int(tp), int(den)) if den else Fraction(1)


def dice(table, order):
    """Rows are predicted codes. Columns are received codes. Order maps received to intended."""
    def one(mask):
        row = np.isin(np.arange(4), mask)
        col = np.isin([0,*order], mask)
        total = table[row].sum() + table[:,col].sum()
        return ratio(table[row][:,col].sum(), total)
    return tuple(one(c) for c in ((1,2,3), (2,3), (3,)))


def alternatives(tables, swap_only=False, trusted=()):
    trusted = set(trusted)
    if not trusted <= set(range(len(tables))):
        raise ValueError("unknown verified index")
    result = []
    for i,(a,b) in enumerate(tables):
        choices = ORDERS[:1] if i in trusted else ORDERS[:2 if swap_only else 6]
        result.append([sum(y-x for x,y in zip(dice(a,p),dice(b,p)))/3 for p in choices])
    return result


def integer_scale(rows):
    scale = 1
    for row in rows:
        for val in row:
            scale = math.lcm(scale, val.denominator)
    return scale, [[v.numerator*(scale//v.denominator) for v in row] for row in rows]


def steps(base, gains, order):
    if base > 0:
        return 0
    for k,i in enumerate(order, start=1):
        base += gains[i]
        if base > 0:
            return k
    return None


def ordering(values):
    return sorted(range(len(values)), key=lambda i:(-values[i],i))


def solve(rows):
    """Strict lead only. Review indices assume each check will confirm the received codes."""
    if not rows or not all(rows):
        raise ValueError("missing case choices")
    scale, raw = integer_scale(rows)
    denom = scale*len(raw)
    nominal = sum(r[0] for r in raw)
    low = sum(min(r) for r in raw)
    high = sum(max(r) for r in raw)
    result = dict(b_minus_a=nominal/denom, interval=[low/denom,high/denom],
                  certified_now=low>0 or high<0, lead="B" if nominal>0 else "A" if nominal<0 else "tie",
                  minimum_to_certify=None, minimum_to_erase=None)
    if nominal == 0:
        return result
    sign = 1 if nominal>0 else -1
    base = low if sign>0 else -high
    gains = [sign*r[0]-min(sign*x for x in r) for r in raw]
    order = ordering(gains)
    minimum = steps(base, gains, order)
    result.update(minimum_to_certify=minimum, verify=order[:minimum],
                  guaranteed_margin=(base+sum(gains[i] for i in order[:minimum]))/denom,
                  previous_margin=(base+sum(gains[i] for i in order[:minimum-1]))/denom if minimum else None)
    left = abs(nominal)
    for k,i in enumerate(order, start=1):
        left -= gains[i]
        if left <= 0:
            result.update(minimum_to_erase=k, erase=[[j,raw[j].index(min(raw[j],key=lambda x:sign*x))]
                                                   for j in order[:k]], residual=left/denom)
            break
    return result


def evaluate(a, b, reference, swap_only=False, trusted=()):
    return solve(alternatives(paired_counts(a,b,reference), swap_only, trusted))


def example():
    y = np.array([[0,1,2,3],[0,1,2,3],[0,1,2,3]],dtype="u1")
    a = np.array([[0,1,3,2],[0,1,3,2],[0,0,0,0]],dtype="u1")
    b = y.copy()
    return a,b,y


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--example",action="store_true")
    group.add_argument("--masks",help="local npz with a, b and reference integer grids [case,...]")
    p.add_argument("--swap-only",action="store_true",help="only codes 2 and 3 might be exchanged")
    p.add_argument("--verified",type=int,nargs="+",default=[],help="zero-based indices with confirmed coding")
    args = p.parse_args()
    if args.example:
        arrays = example()
    else:
        with np.load(args.masks,allow_pickle=False) as x:
            arrays = tuple(x[k] for k in ("a","b","reference"))
    result = evaluate(*arrays,swap_only=args.swap_only,trusted=args.verified)
    print(json.dumps(dict(result=result, order_indices=ORDERS),indent=2))


if __name__ == "__main__":
    main()
