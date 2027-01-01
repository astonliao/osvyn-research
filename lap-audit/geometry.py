"""Separate a gate-counter event, geometric evidence, and an estimate on truncated input."""
from bisect import bisect_right
from collections import defaultdict
import json
from math import ceil
from pathlib import Path
from random import Random
from statistics import mean,median
import sys
from archive import check,Trials,sha
from census import interval,store
from courses import reference
import timer


def project(row,gate):
    x,y,z,u,v,_ = gate
    a,b = row[1]-x,row[2]-y
    return a*u+b*v,b*u-a*v,row[3]-z


def crossing(rows,gate,width=1.45):
    for a,b in zip(rows,rows[1:]):
        x,y,z = project(a,gate)
        p,q,r = project(b,gate)
        if x<0<=p:
            f = -x/(p-x)
            if max(abs(y+f*(q-y)),abs(z+f*(r-z)))<width/2:
                return a[0]+f*(b[0]-a[0])
    return None


def legs(rows):
    events = timer.wraps(rows,False)
    jumps = {int(r[4]):i for i,r in enumerate(rows) if i and r[4]!=rows[i-1][4]}
    check(all(b[4]-a[4] in (0,1) for a,b in zip(rows,rows[1:])), 'inspect broken count')
    for e in events:
        k = e.count-1
        if k>0:
            start = jumps[k]
            yield k,start,e.row,jumps.get(k+2,len(rows))
    if rows[-1][4]==21 and rows[-1][2]<3:
        yield 21,jumps[21],None,len(rows)


def feature(prefix,gate):
    """No future data argument. Return None on unavailable or nonpositive closing speed."""
    t = prefix[-1][0]
    i = bisect_right([r[0] for r in prefix],t-.05)-1
    if i<0:
        return None
    d = project(prefix[-1],gate)[0]
    speed = (d-project(prefix[i],gate)[0])/(t-prefix[i][0])
    return -d/speed if speed>0 else None


def inspect(rows,i,gate):
    cases,probes = [],[]
    for k,a,b,c in legs(rows):
        t = rows[c-1 if b is None else b][0]
        segment = rows[a:c]
        at = crossing(segment,gate)
        match = crossing(segment,gate,1.25)
        case = dict(file=i,k=k,inferred=b is None,record=t,crossing=at,tight=match,
                    lag=t-at if at is not None else None,
                    distance=project(rows[c-1 if b is None else b],gate)[0])
        cases.append(case)
        if b is None:
            continue
        first = next((j for j in range(a,b) if rows[j][2]<3),None)
        if first is None:
            continue
        for delay in (0,50,100):
            j = next((j for j in range(first,b) if rows[j][0]>=rows[first][0]+delay/1000),None)
            if j is not None:
                raw = feature(rows[:j+1],gate)
                probes.append(dict(file=i,k=k,delay=delay,raw=raw,target=t-rows[j][0],cut=rows[j][0]))
    return cases,probes


def clip(t):
    return max(0.,min(2.,t))


def summary(data):
    if not data:
        return dict(n=0)
    return dict(n=len(data),mean=mean(data),median=median(data),
                p95=sorted(data)[ceil(.95*len(data))-1],lo=min(data),hi=max(data))


def fit(probes):
    def calibrate(data):
        base = median(r['target'] for r in data)
        adj = median(r['target']-clip(r['raw']) for r in data if r['raw'] is not None)
        return dict(median=base,adjustment=adj)
    return {str(d):calibrate([r for r in probes if r['delay']==d]) for d in (0,50,100)}


def predict(raw,model):
    base = model['median']
    return dict(cut=0.,constant=clip(base),linear=clip(raw) if raw is not None else clip(base),
                corrected=clip(clip(raw)+model['adjustment']) if raw is not None else clip(base))


def report(items,count,model):
    n = len(items)
    errors = defaultdict(list)
    diffs = defaultdict(list)
    for row in items:
        preds = predict(row['raw'],model)
        signed = {k:v-row['target'] for k,v in preds.items()}
        for k,v in signed.items():
            errors[k].append(v)
        diffs[row['file']].append(abs(signed['corrected'])-abs(signed['constant']))
    data = dict(eligible=n,excluded=count-n,files=len(diffs),fallback=sum(x['raw'] is None for x in items))
    if not n:
        return data
    for k,v in errors.items():
        e = list(map(abs,v))
        worst = items[e.index(max(e))]
        data[k] = dict(absolute=summary(e),bias=mean(v),worst=[worst['file'],worst['k']])
    groups = [(sum(a),len(a)) for a in diffs.values()]
    rng = Random(619)
    values = []
    for _ in range(5000):
        a,b = zip(*rng.choices(groups,k=len(groups)))
        values.append(sum(a)/sum(b))
    data['paired'] = interval(values)
    x,y = [data[k]['absolute'] for k in ('corrected','constant')]
    data['change'] = x['mean']-y['mean']
    data['meets'] = len(groups)>=20 and data['change']<=-.01 and data['paired'][1]<0 and x['p95']<=y['p95']
    return data


def geometry(cases):
    return dict(n=len(cases),passages=sum(e['crossing'] is not None for e in cases),
                tighter=sum(e['tight'] is not None for e in cases),
                without=[[e['file'],e['k']] for e in cases if e['crossing'] is None],
                lag=summary([e['lag'] for e in cases if e['lag'] is not None]),
                distance=summary([e['distance'] for e in cases]),
                worst=max((e for e in cases if e['lag'] is not None),
                          key=lambda e:abs(e['lag']),default=None))


def measure(mode,cache,folder):
    check(mode in ('geometry-dev','geometry-test'))
    dev = mode.endswith('dev')
    data = Trials(cache)
    gate = reference(data)[0]
    cases,probes = [],[]
    for i in (range(1,63) if dev else range(63,187)):
        c,p = inspect(list(data.rows(i)),i,gate)
        cases.extend(c)
        probes.extend(p)
    model = fit(probes) if dev else json.loads((folder/'geometry-dev.json').read_text())['model']
    details = dict(cases=cases,probes=probes)
    store(folder/(mode+'-detail.json'),details)
    result = dict(model=model,digest=sha((folder/(mode+'-detail.json')).read_bytes()))
    for inferred in (False,True):
        members = [e for e in cases if e['inferred']==inferred]
        result['inferred' if inferred else 'counter'] = geometry(members)
    for target,name in ((True,'third'),(False,'transfer')):
        group = [r for r in probes if (r['k']==21)==target]
        count = sum((r['k']==21)==target and not r['inferred'] for r in cases)
        result[name] = {str(d):report([r for r in group if r['delay']==d],count,model[str(d)])
                        for d in (0,50,100)}
    result['primary'] = result['third']['0'].get('meets',False) if not dev else None
    store(folder/(mode+'.json'),result)
    print(mode,len(cases),'legs and',len(probes),'known-event deletions',flush=True)


if __name__=='__main__':
    measure(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
