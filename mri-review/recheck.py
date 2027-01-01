"""Independent audit. Rebuild votes on Boolean grids. No contingency tables or sorted gains."""
from fractions import Fraction
from itertools import permutations
import math

import numpy as np

from reader import require


def raw_dice(x,y):
    union = np.count_nonzero(x) + np.count_nonzero(y)
    return Fraction(2*np.count_nonzero(x & y),union) if union else Fraction(1)


def oracle(a,b,y):
    points = []
    original = []
    for c,t,r in zip(a,b,y):
        estimates = [(c>=k,t>=k) for k in (1,2,3)]
        choices = []
        for perm in permutations([1,2,3]):
            actual = np.asarray([0,*perm],dtype="u1")[r]
            one = [(raw_dice(x,actual>=k),raw_dice(z,actual>=k))
                   for k,(x,z) in enumerate(estimates,1)]
            if perm==(1,2,3):
                original.append(one)
            choices.append(sum(z-x for x,z in one)/3)
        points.append(choices)
    return points,original


def envelope(rows):
    """Dynamic program over number of checked cases or modified cases. Exact integer units."""
    denom = 1
    for row in rows:
        for v in row:
            denom = math.lcm(v.denominator,denom)
    units = [[int(x*denom) for x in row] for row in rows]
    nominal = sum(r[0] for r in units)
    if not nominal:
        return None,None
    sign = 1 if nominal>0 else -1
    # Best guaranteed margin with k checks and smallest possible margin within k substitutions.
    checked, faulty = [0],[0]
    for row in units:
        ref = sign*row[0]
        worst = min(sign*v for v in row)
        checked = ([checked[0]+worst]+
                   [max(u+ref,v+worst) for u,v in zip(checked,checked[1:])]+
                   [checked[-1]+ref])
        faulty = ([faulty[0]+ref]+
                  [min(u+worst,v+ref) for u,v in zip(faulty,faulty[1:])]+
                  [faulty[-1]+worst])
    minimum = next(i for i,v in enumerate(checked) if v>0)
    erase = next((i for i,v in enumerate(faulty) if v<=0),None)
    return minimum,erase


def audit(a,b,y,report,witness):
    rows,original = oracle(a,b,y)
    for j,name in enumerate(("flat","nested")):
        stats = report["models"][name]
        for k,label in enumerate(("whole","core","enhancing")):
            score = sum(case[k][j] for case in original)/len(y)
            require(abs(stats["regions"][label]["dice"]-float(score))<1e-12,"case Dice mismatch")
    for modes,key in ((2,"only_23"),(6,"any_permutation")):
        tab = [v[:modes] for v in rows]
        bound = report["stress"][key]
        low = sum(min(r) for r in tab)/len(y)
        high = sum(max(r) for r in tab)/len(y)
        require(bound["interval"]==[float(low),float(high)],"unattainable interval")
        require([float(sum(col)/len(y)) for col in zip(*tab)]==bound["global_gaps"],"global test failed")
        count,erase = envelope(tab)
        require((count,erase)==(bound["minimum_to_certify"],bound["minimum_to_erase"]),"suboptimal count")
        if count is None:
            continue
        proof = witness[key]
        sign = 1 if sum(r[0] for r in tab)>0 else -1
        checked = set(proof["verify"])
        require(len(checked)==count and checked<=set(range(len(y))),"invalid inspection list")
        result = sum(sign*r[0] if i in checked else min(sign*x for x in r) for i,r in enumerate(tab))
        require(result>0 and float(result/len(y))==bound["guaranteed_margin"],"failed verification witness")
        if erase is not None:
            changes = dict(proof["erase"])
            require(len(changes)==erase and set(changes)<=set(range(len(y))),"invalid replacement list")
            loss = sum(sign*r[changes.get(i,0)] for i,r in enumerate(tab))
            require(loss<=0 and float(loss/len(y))==bound["residual"],"failed substitution witness")
    return dict(checked=len(y),mappings=len(rows)*6,grids=True,dynamic_programs=2)

