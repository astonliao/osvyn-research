"""File-level paired inference over all archived autonomous time trials."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from statistics import mean,median
from archive import Trials,check
import timer


def interval(xs):
    n = len(xs)
    if n==0:
        return None
    ordered = sorted(xs)
    def point(pos):
        j = int(pos)
        return ordered[j]+(pos-j)*(ordered[min(n-1,j+1)]-ordered[j])
    return [point(.025*(n-1)),point(.975*(n-1))]


def store(p,obj):
    p.write_text(json.dumps(obj,allow_nan=False,indent=2,sort_keys=True)+'\n')


def pool(group,key):
    stats = [(i,item['stats'][key]) for i,item in enumerate(group,1)]
    ts = [(t,i) for i,s in stats for t in s['times']]
    result = dict(raw=sum(s['raw'] for i,s in stats),n=len(ts),
                  inferred=sum(s['added'] for i,s in stats),
                  unfiltered_inferred=sum(s['inferred_raw'] for i,s in stats))
    if ts:
        result.update(mean=mean(x for x,i in ts),median=median(x for x,i in ts),
                      fastest=list(min(ts)),slowest=list(max(ts)))
    return result


def compare(group,k,draws):
    a,b = 'supplement'+str(k),'observed'+str(k)
    def totals(row):
        p,q = row['stats'][a],row['stats'][b]
        return (len(p['times']),sum(p['times']),len(q['times']),sum(q['times']))
    tab = list(map(totals,group))
    def metrics(t):
        i,y,j,z = map(sum,zip(*t))
        return ((i-j)/i if i else None,y/i-z/j if j and i else None)
    ratios,diffs = [],[]
    for draw in draws:
        ratio,gap = metrics([tab[i] for i in draw])
        if ratio is not None:
            ratios.append(ratio)
        if gap is not None:
            diffs.append(gap)
    r,d = metrics(tab)
    return dict(inferred_fraction=r,share_interval=interval(ratios),mean_change=d,
                mean_interval=interval(diffs),draws_with_both=len(diffs),
                changed_minimum=pool(group,a).get('fastest')!=pool(group,b).get('fastest'))


def summarize(cache,out):
    data = Trials(cache)
    all_rows,hashes,paths = [],set(),{}
    for i in range(1,187):
        rows = list(data.rows(i))
        content = sha256(data.bytes(i)).hexdigest()
        hashes.add(content)
        signature = sha256(repr(rows).encode()).hexdigest()
        paths.setdefault(signature,[]).append(i)
        summary = timer.audit(rows)
        summary['file'] = i
        all_rows.append(summary)
    names = list(all_rows[0]['stats'])
    rng = random.Random(920)
    draws = [rng.choices(range(186),k=186) for _ in range(5000)]
    stats = {name:pool(all_rows,name) for name in names}
    comparisons = {str(k):compare(all_rows,k,draws) for k in (1,3)}
    mean_change = comparisons['1']['mean_change']
    prop = comparisons['3']['inferred_fraction']
    result = dict(files=186,unique_files=len(hashes),unique_signals=len(paths),
                  duplicates=[v for v in paths.values() if len(v)>1],
                  points=sum(a['rows'] for a in all_rows),terminal=dict(Counter(str(a['end']) for a in all_rows)),
                  discontinuities=sum(a['discontinuities'] for a in all_rows),
                  duplicate_ticks=sum(a['duplicate_ticks'] for a in all_rows),
                  inferred_files=[a['file'] for a in all_rows if a['inferred']],
                  stats=stats,paired=comparisons,
                  primary=bool((prop is not None and prop>=.05) or
                               any(p['changed_minimum'] for p in comparisons.values()) or
                               (mean_change is not None and abs(mean_change)>=.020)),
                  case_digest=sha256(json.dumps(all_rows,sort_keys=True).encode()).hexdigest())
    store(out/'census.json',result)
    store(out/'file-audit.json',all_rows)
    print('Replayed both counter implementations on',len(all_rows),'files',flush=True)
    return result


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('cache',type=Path)
    p.add_argument('out',type=Path)
    args = p.parse_args()
    summarize(args.cache,args.out)
