"""Offline grouped review policy for binary scores. Python standard library only."""
import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

GRID = (.50,.65,.75,.80,.85,.90,.925,.95,.965,.975,.985,.99,.995)
ACTIONS = ('negative_only','any_positive')
TARGET = .05
ALPHA = .05


@dataclass(frozen=True)
class Group:
    key: str
    action: str
    confidence: float
    wrong: bool
    size: int
    fp: int
    fn: int


def group(rows, labeled=True):
    """Each item has (group, event, score, optional label). Reject ambiguous joins."""
    by_key = defaultdict(dict)
    for key, event, score, label in rows:
        if not (key and event and 0 <= score <= 1):
            raise ValueError('Expected IDs and finite probabilities')
        if (labeled and label not in (0,1)) or (not labeled and label is not None):
            raise ValueError('Expected reference labels only during calibration or evaluation')
        if event in by_key[key]:
            raise ValueError('Duplicate (group, event)')
        by_key[key][event] = (score,label)
    if not by_key:
        raise ValueError('Empty group inventory')
    result = []
    for key in sorted(by_key):
        pairs = list(by_key[key].values())
        confident = min(max(p,1-p) for p,_ in pairs)
        action = ACTIONS[int(any(p>=.5 for p,_ in pairs))]
        fp = sum(p>=.5 and y==0 for p,y in pairs)
        fn = sum(p<.5 and y==1 for p,y in pairs)
        result.append(Group(key,action,confident,bool(fp+fn),len(pairs),fp,fn))
    return result


def lower_tail(k,n,risk=TARGET):
    """P(Binomial(n,risk) <= k). Do not certify an empty bucket."""
    if not 0 <= k <= n or not 0 < risk < 1:
        raise ValueError('Invalid binomial parameters')
    if k == n:
        return 1.
    # Start at k when the lower tail is small. For the upper half use symmetry.
    if k > n*risk:
        return max(0.,1-lower_tail(n-k-1,n,1-risk))
    logpmf = (math.lgamma(n+1)-math.lgamma(k+1)-math.lgamma(n-k+1)
              + k*math.log(risk)+(n-k)*math.log1p(-risk))
    relative, total = 1.,1.
    for i in range(k,0,-1):
        relative *= i*(1-risk)/((n-i+1)*risk)
        total += relative
        if relative < 1e-16*total:
            break
    return min(1.,math.exp(logpmf)*total)


def adjust(tests):
    worst = 0.
    for i,t in enumerate(sorted(tests,key=lambda r:r['p'])):
        worst = max(worst,min(1.,t['p']*(len(tests)-i)))
        t['holm'] = worst
        t['bonferroni'] = min(1.,t['p']*len(tests))


def calibrate(groups):
    tests = []
    for a in ACTIONS:
        for cut in GRID:
            kept = [g for g in groups if g.action==a and g.confidence>=cut]
            k = sum(g.wrong for g in kept)
            tests.append(dict(action=a,cut=cut,n=len(kept),errors=k,p=lower_tail(k,len(kept))))
    adjust(tests)
    policies = {}
    for col in ('holm','bonferroni'):
        policies[col] = {a:min((t['cut'] for t in tests if t['action']==a and
                               t[col]<=ALPHA),default=None) for a in ACTIONS}
    options = []
    empirical = []
    for cut in GRID:
        rows = [t for t in tests if t['cut']==cut]
        passing = [t for t in rows if t['holm']<=ALPHA]
        options.append((sum(t['n'] for t in passing),cut,
                        {t['action']:cut if t in passing else None for t in rows}))
        n = sum(t['n'] for t in rows)
        if n and sum(t['errors'] for t in rows) <= n*TARGET:
            empirical.append((n,cut))
    policies['shared'] = max(options)[2]
    policies['empirical'] = dict.fromkeys(ACTIONS,max(empirical,default=(0,None))[1])
    policies['fixed'] = dict.fromkeys(ACTIONS,.95)
    return dict(policies=policies,tests=tests)


def accept(g,cuts):
    t = cuts[g.action]
    return t is not None and g.confidence>=t


def table(path,labeled):
    with open(path,encoding='utf-8-sig',newline='') as f:
        rows = csv.DictReader(f)
        if rows.fieldnames != ['group','event','score']+(['label'] if labeled else []):
            raise ValueError('Wrong CSV header')
        for r in rows:
            if None in r or not all(re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]{0,95}',r[k] or '')
                                    for k in ['group','event']):
                raise ValueError('Invalid identifier or CSV width')
            yield r['group'],r['event'],float(r['score']),int(r['label']) if labeled else None


def route(train,calibration,incoming,output):
    with open(train,encoding='utf-8-sig',newline='') as f:
        reader = csv.reader(f)
        if next(reader,None)!=['group']:
            raise ValueError('Expected a group column')
        seen = set()
        for row in reader:
            if len(row)!=1 or not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]{0,95}',row[0]):
                raise ValueError('Invalid training source')
            seen.add(row[0])
    if not seen:
        raise ValueError('Empty training source inventory')
    a = group(table(calibration,True))
    b = group(table(incoming,False),False)
    ca,cb = {g.key for g in a},{g.key for g in b}
    if seen & (ca|cb) or ca & cb:
        raise ValueError('Shared source across partitions. Rebuild independent partitions before fitting.')
    detail = calibrate(a)
    cuts = detail['policies']['holm']
    result = []
    for g in sorted(b,key=lambda z:(accept(z,cuts),z.confidence,z.key)):
        result.append((g.key,g.size,g.action,g.confidence,cuts[g.action],
                       'auto' if accept(g,cuts) else 'review'))
    with open(output,'x',encoding='utf-8',newline='') as f:
        w = csv.writer(f)
        w.writerow(['group','events','action','confidence','cutoff','route'])
        w.writerows(result)
    return dict(calibration_groups=len(a),incoming_groups=len(b),
                review=sum(r[-1]=='review' for r in result),**detail)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ('training_ids','calibration','incoming','new_output'):
        parser.add_argument(label,type=Path)
    args = parser.parse_args()
    print(json.dumps(route(*vars(args).values()),indent=2))
