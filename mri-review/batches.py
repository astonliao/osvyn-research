"""Exact review policy for up to five known import batches. A batch check verifies all its rows."""
import argparse
from collections import Counter
from fractions import Fraction
from functools import lru_cache
import itertools
import json
import math

import numpy as np

from certificate import ORDERS, alternatives, integer_scale, ordering, paired_counts
from reader import require
from recheck import oracle

PRIORS = {"low": (45,1,1,1,1,1), "uniform": (1,1,1,1,1,1)}
LABELS = tuple("".join(map(str,v)) for v in ORDERS)


def group(rows, groups):
    groups = list(groups)
    require(len(rows)==len(groups)>0 and all(isinstance(g,(int,np.integer)) for g in groups),
            "one integer batch index per case required")
    n = len(set(groups))
    require(n<=5 and set(groups)==set(range(n)),"expected contiguous batches starting with 0, at most five")
    return [[sum(r[j] for r,g in zip(rows,groups) if g==i) for j in range(6)] for i in range(n)]


def inspect_state(rows,prior,start=None):
    """Cost returned in units of sum(prior)**remaining. Only observable answers enter the policy."""
    n = len(rows)
    den = sum(prior)
    widths = [(min(row),max(row)) for row in rows]
    actions = {}
    @lru_cache(None)
    def node(state):
        unknown = [i for i,v in enumerate(state) if v<0]
        fixed = sum(row[v] for row,v in zip(rows,state) if v>=0)
        lo = fixed+sum(widths[i][0] for i in unknown)
        hi = fixed+sum(widths[i][1] for i in unknown)
        if lo>0 or hi<0 or lo==hi==0:
            actions[state] = "B" if lo>0 else "A" if hi<0 else "tie"
            return 0
        def cost(i):
            return den**len(unknown) + sum(w*node(state[:i]+(j,)+state[i+1:]) for j,w in enumerate(prior))
        best,i = min((cost(i),i) for i in unknown)
        actions[state] = i
        return best
    root = (-1,)*n if start is None else start
    expected = Fraction(node(root),den**root.count(-1))
    node.cache_clear()
    return expected,actions


def verify_policy(units, prior, expected, policy):
    """Evaluate all complete assignments. Recompute every stopping condition from remaining ranges."""
    n = len(units)
    ranked = ordering([max(row)-min(row) for row in units])
    orders = list(itertools.permutations(range(n)))
    masks = [[sum(1<<j for j in order[:k]) for k in range(n)] for order in orders]
    total = sum(prior)**n
    stats = [0]*(1<<n)
    lengths = Counter()
    decisions = Counter()
    world_count = Counter()
    fixed_exhaustive = [0]*len(orders)
    longest_fixed = [0]*len(orders)
    for world in itertools.product(range(6),repeat=n):
        z = [row[v] for row,v in zip(units,world)]
        mass = math.prod(prior[j] for j in world)
        gap = sum(z)
        sign = "B" if gap>0 else "A" if gap<0 else "tie"
        decisions[sign] += mass
        world_count[sign] += 1
        # For each subset independently ask if a sign change or a tie remains attainable.
        unknown = []
        for mask in range(1<<n):
            available = [i for i in range(n) if not (mask&(1<<i))]
            low = gap-sum(z[i]-min(units[i]) for i in available)
            high = gap+sum(max(units[i])-z[i] for i in available)
            uncertain = low<=0<=high and low!=high
            unknown.append(uncertain)
            if uncertain:
                stats[mask] += mass
        history = [-1]*n
        used = 0
        for k in range(n+1):
            decision = policy[tuple(history)]
            if not unknown[used]:
                require(decision==sign,"wrong decision or late stop")
                lengths[k] += mass
                break
            require(isinstance(decision,int) and history[decision]==-1,"invalid query or premature stop")
            history[decision] = world[decision]
            used |= 1<<decision
        for i,path in enumerate(masks):
            cost = sum(unknown[mask] for mask in path)
            fixed_exhaustive[i] += mass*cost
            longest_fixed[i] = max(longest_fixed[i],cost)
    require(sum(lengths.values())==total and sum(k*w for k,w in lengths.items())==expected*total,
            "conditional cost mismatch")
    require(fixed_exhaustive==[sum(stats[m] for m in path) for path in masks],"fixed cost mismatch")
    @lru_cache(None)
    def best_fixed(mask):
        if mask == (1<<n)-1:
            return 0
        return stats[mask]+min(best_fixed(mask|1<<j) for j in range(n) if not mask&(1<<j))
    require(min(fixed_exhaustive)==best_fixed(0),"ordering optimum mismatch")
    optimal = fixed_exhaustive.index(min(fixed_exhaustive))
    wide = orders.index(tuple(ranked))
    best = Fraction(fixed_exhaustive[optimal],total)
    nominal = sum(row[0] for row in units)
    original = "B" if nominal>0 else "A" if nominal<0 else "tie"
    return dict(worlds=sum(world_count.values()),orders=len(orders),per_decision=dict(world_count),
                mass_by_decision=dict(decisions), mass=total, adaptive_mass_by_cost=dict(lengths),
                incoming=original, probability_changed=1-decisions[original]/total,
                expected=float(expected),worst=max(lengths), optimal_fixed=float(best),
                fixed_worst=longest_fixed[optimal], width=fixed_exhaustive[wide]/total,
                width_worst=longest_fixed[wide], all=n, saving=float(best-expected),
                saving_fraction=str(best-expected), gain_test=best-expected>=Fraction(1,10))


def check(a,b,reference):
    groups = np.arange(len(a))%5
    rows = group(alternatives(paired_counts(a,b,reference)),groups)
    second = group(oracle(a,b,reference)[0],groups)
    require(rows==second,"disagreeing weights")
    _,units = integer_scale(rows)
    _,others = integer_scale(second)
    # The offline display uses only five large aggregate groups. Check every sign after rounding.
    rounded = [[round(x*10**12/len(a)) for x in row] for row in rows]
    def sign(value):
        return (value>0)-(value<0)
    for world in itertools.product(range(6),repeat=5):
        gap = sum(u[i] for u,i in zip(units,world))
        display = sum(u[i] for u,i in zip(rounded,world))
        require(sign(gap)==sign(display),"rounded display changes decision")
    report = {"aggregate_trillionths":rounded}
    for name,prior in PRIORS.items():
        expected,policy = inspect_state(units,prior)
        report[name] = verify_policy(others,prior,expected,policy)
    return report


def confirmed(items,n):
    current = [-1]*n
    for item in items:
        num,key = item.split("=")
        i = int(num)
        require(0<=i<n and key in LABELS,"unknown batch or mapping")
        require(current[i] in (-1,LABELS.index(key)),"conflicting batch mappings, split and recheck")
        current[i] = LABELS.index(key)
    return tuple(current)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("masks",help="local npz with a, b, reference and batches")
    p.add_argument("--prior",choices=PRIORS,default="low")
    p.add_argument("--confirmed",nargs="*",default=[],help="verified entire imports, e.g. 0=123 1=132")
    args = p.parse_args()
    with np.load(args.masks,allow_pickle=False) as x:
        rows = group(alternatives(paired_counts(x["a"],x["b"],x["reference"])),x["batches"])
    start = confirmed(args.confirmed,len(rows))
    expected,policy = inspect_state(integer_scale(rows)[1],PRIORS[args.prior],start)
    action = policy[start]
    answer = {"expected_further_checks":float(expected)}
    answer["check_batch" if isinstance(action,int) else "decision"] = action
    print(json.dumps(answer,indent=2))


if __name__=="__main__":
    main()
