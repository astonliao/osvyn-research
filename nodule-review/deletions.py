"""Exact case-removal stress test using paired threshold bounds."""
from intake import check
from math import isfinite
from heapq import nlargest
from dataclasses import dataclass


@dataclass
class Prefix:
    score: float
    hits: list
    errors: list
    total: int


def sweep(samples,upper):
    out = []
    levels = sorted({float(y) for case in samples for y in case.best if isfinite(y)},reverse=True)
    for t in levels:
        h = [int((s.best>t if upper else s.best>=t).sum()) for s in samples]
        f = [int((s.false>=t).sum()) for s in samples]
        out.append(Prefix(t,h,f,sum(f)))
    zeros = [0]*len(samples)
    h = [sum(map(isfinite,s.best)) for s in samples] if upper else zeros
    outside = Prefix(None,h,zeros,0)
    return out+[outside] if upper else [outside]+out


def candidates(items,k,m,upper):
    possible = []
    for item in items:
        if item.score is None:
            possible.append(item)
            if upper:
                break
            continue
        if upper and item.total<=m:
            continue
        if not upper and item.total<=m:
            possible = [item]
            continue
        always = item.total - sum(nlargest(k,item.errors))>m
        if always and not upper:
            break
        possible.append(item)
        if always:
            break
    return possible


def maximize(k,values,a,b,limit,need):
    """At most limit units of a, at least need units of b, exactly k scans."""
    if limit<0:
        return None
    if sum(nlargest(k,a))<=limit:
        a = [0]*len(values)
        limit = 0
    if need<=0:
        b = [0]*len(values)
        need = 0
    dp = [{} for _ in range(k+1)]
    dp[0][0,0] = (0,0)
    for i,(v,x,y) in enumerate(zip(values,a,b)):
        for j in range(min(k,i+1),0,-1):
            dst = dp[j]
            for (u,w),(gain,mask) in dp[j-1].items():
                if u+x>limit:
                    continue
                state = u+x,min(need,w+y)
                if state not in dst or dst[state][0]<gain+v:
                    dst[state] = (gain+v,mask | (1<<i))
    return max((v for (u,w),v in dp[k].items() if w==need),default=None)


def actual(samples,deleted):
    """Literal top list on the reduced cohort, with all scores tied at the pivot excluded."""
    remaining = [r for i,r in enumerate(samples) if not (deleted>>i)&1]
    negatives = sorted((float(t) for r in remaining for t in r.false),reverse=True)
    cutoff = negatives[len(remaining)] if len(remaining)<len(negatives) else -float('inf')
    return sum(sum(float(h)>cutoff for h in r.best) for r in remaining)


def worst(pair,refs,k,scale,penalty):
    m = len(refs)-k
    top = candidates(pair[0],k,m,True)
    bottom = candidates(pair[1],k,m,False)
    best = None
    for a in top:
        limit = 0 if a.score is None else a.total-m-1
        for b in reversed(bottom):
            values = [scale*(i-j)-penalty*r for i,j,r in zip(a.hits,b.hits,refs)]
            total = sum(values)
            if best is not None and total-sum(nlargest(k,values))>=best[0]:
                continue
            win = maximize(k,values,a.errors,b.errors,limit,b.total-m)
            if win is not None and (best is None or total-win[0]<best[0]):
                best = total-win[0],win[1]
    check(best is not None and bin(best[1]).count('1')==k)
    return best


def profile(a,b,limit=15):
    check(len(a)==len(b) and 0<=limit<len(a))
    check(len({s.person for s in a})==len(a))
    check(all(x.person==y.person and len(x.best)==len(y.best) for x,y in zip(a,b)))
    refs = [len(x.best) for x in a]
    check(sum(refs)>sum(nlargest(limit,refs)),'deletions can remove all references')
    pair = sweep(a,True),sweep(b,False)
    curve = []
    for k in range(limit+1):
        row = dict(removed=k)
        for name,scale,penalty in [('lead',1,0),('target',100,3)]:
            value,mask = worst(pair,refs,k,scale,penalty)
            n = sum(r for i,r in enumerate(refs) if not (mask>>i)&1)
            u,v = actual(a,mask),actual(b,mask)
            check(n>0 and scale*(u-v)-penalty*n==value,'failed to reproduce deletion')
            row[name] = dict(minimum=value,example=dict(sphere=u,multiview=v,references=n))
        curve.append(row)
        if row['lead']['minimum']<=0 and row['target']['minimum']<0:
            break
    return curve
