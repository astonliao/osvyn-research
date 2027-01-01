"""Smallest interval certificates for a race winner. No third-party solver."""
import argparse
import csv
from decimal import Decimal
from io import StringIO
import json
from math import ceil,floor
from pathlib import Path
from archive import Trials,check,sha
from census import store
from score import Race
import courses


def fastest(known,unresolved):
    """Each record is [identifier, time as a decimal string]. Identifiers must be unique."""
    ids = set()
    for name,base in known+unresolved:
        check(isinstance(name,str) and name and name not in ids,'invalid identifier')
        check(isinstance(base,str) and Decimal(base).is_finite() and Decimal(base)>=0,'invalid time')
        ids.add(name)
    candidates = [(Decimal(t),name) for name,t in known if 15<=Decimal(t)<=30]
    check(candidates,'at least one eligible fixed record required')
    best = min(candidates)[0]
    fixed = sorted(name for t,name in candidates if t==best)
    pending = []
    for name,t in unresolved:
        if Decimal(t)<=best:
            pending.append(dict(record=name,minimum_delay=str(max(Decimal(0),Decimal(15)-Decimal(t))),
                                maximum_delay=str(best-Decimal(t))))
    return dict(fixed_seconds=str(best),fixed_leaders=fixed,contenders=pending,
                unresolved=len(unresolved),required_worst_case=len(pending))


def decide(intervals,answers):
    """Return a certificate relative to an answer ledger. All scores are integer units."""
    check(len(intervals)==len(answers)>0,'length')
    check(all(type(x) is int for x in answers),'answers must be integers')
    check(all(len(x)==4 and all(type(t) is int for t in x) and x[0]<=x[1] and x[2]<=x[3]
              for x in intervals),'bad interval')
    low = [b-y for x,y,b,c in intervals]
    high = [c-x for x,y,b,c in intervals]
    check(all(a<=d<=b for a,d,b in zip(low,answers,high)),'inconsistent ledger')
    ix = [i for i in range(len(low)) if low[i]<high[i]]
    lo,hi = sum(low),sum(high)
    # Choose practical schedules without using the hidden scores.
    forward = lo+hi>=0
    j = 0 if forward else 2
    schedules = dict(file=ix,width=sorted(ix,key=lambda i:low[i]-high[i]),
                     side=sorted(ix,key=lambda i:intervals[i][j]-intervals[i][j+1]))
    truth = sum(answers)
    if truth>0:
        schedules['minimum'] = sorted(ix,key=lambda i:low[i]-answers[i])
    elif truth<0:
        schedules['minimum'] = sorted(ix,key=lambda i:answers[i]-high[i])
    else:
        schedules['minimum'] = ix
    counts = {}
    selected = []
    for name,order in schedules.items():
        l,h = lo,hi
        n = 0
        for i in order:
            if l>0 or h<0 or l==h:
                break
            if name=='minimum':
                selected.append(i)
            l += answers[i]-low[i]
            h -= high[i]-answers[i]
            n += 1
        check(l<=truth<=h and (l>0 or h<0 or l==h))
        counts[name] = n
    check(counts['minimum']==min(counts.values()))
    return dict(checks=counts,unknown=len(ix),witness=selected,total=truth,before=[lo,hi])


def archive_triples(source):
    known,missing = [],[]
    for i in range(1,187):
        clock = []
        prior = None
        for row in csv.DictReader(StringIO(source.bytes(i).decode())):
            count = Decimal(row['acc_gate_idx'])
            t = Decimal(row['t'])
            if prior is not None and count==prior+1 and prior%7==0:
                clock.append(t)
            prior = count
        for j,(a,b) in enumerate(zip(clock,clock[3:]),1):
            known.append([f'{i}.{j}',str(b-a)])
        if count==21 and Decimal(row['py'])<3 and len(clock)>=3:
            missing.append([f'{i}.{len(clock)-2}',str(t-clock[-3])])
    return known,missing


def entry(r,cut,gate):
    t,x,y,unknown = r.prefix(cut,gate)
    actual = round(r.score*10**9)
    if not unknown:
        return actual,actual,actual
    return floor(x*10**9),ceil(y*10**9),actual


def simulate(folder):
    tracks = courses.read(folder/'courses.txt')
    grid = {}
    lookup = {}
    for row in (folder/'held.txt').read_text().splitlines():
        r = Race(row)
        if r.steps==4:
            lookup[r.env,r.arm] = r
    keys = sorted({env for env,a in lookup})
    check(len(keys)==432 and len(lookup)==864)
    for k in range(5):
        obs,answers,ids,omitted = [],[],[],[]
        for env in keys:
            a,b = lookup[env,0],lookup[env,1]
            gate = tracks[a.layout][1][0]
            x,y,z = entry(a,k,gate)
            p,q,r = entry(b,k,gate)
            obs.append([x,y,p,q])
            answers.append(r-z)
            ids.append(a.layout)
            omitted.append(x==y and p==q)
        total = decide(obs,answers)
        total['witness'] = [keys[i] for i in total['witness']]
        counts = []
        reversals = []
        for code in sorted(set(ids)):
            ix = [i for i,v in enumerate(ids) if v==code]
            check(len(ix)==9)
            result = decide([obs[i] for i in ix],[answers[i] for i in ix])
            kept = [answers[i] for i in ix if omitted[i]]
            if sum(kept)*result['total']<0:
                reversals.append(dict(layout=code,retained=len(kept),full=result['total']/9e9,
                                      selected=sum(kept)/(len(kept)*1e9)))
            counts.append(result['checks'])
        total['layout_checks'] = {k:sum(v[k] for v in counts) for k in counts[0]}
        total['omission_reversals'] = reversals
        grid[str(k*.5)] = total
    return grid


def study(cache,folder):
    known,missing = archive_triples(Trials(cache))
    raw = json.loads((folder/'census.json').read_text())
    check(len(known)==raw['stats']['observed3']['n'] and
          len(missing)==raw['stats']['supplement3']['inferred'])
    t = fastest(known,missing)
    check(abs(float(t['fixed_seconds'])-raw['stats']['observed3']['fastest'][0])<1.e-12)
    result = dict(triples=t,sim=simulate(folder))
    store(folder/'certificates.json',result)
    print('Verified timing alternatives and 245 pooled or layout certificates',flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('file',type=Path)
    p.add_argument('out',nargs='?',type=Path)
    a = p.parse_args()
    if a.out:
        study(a.file,a.out)
    else:
        data = json.loads(a.file.read_text())
        answer = fastest(**data) if 'known' in data else decide(**data)
        print(json.dumps(answer,indent=2))
