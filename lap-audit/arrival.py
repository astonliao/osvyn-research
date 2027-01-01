"""Secondary deletion test. Use only the prefix and earlier observed laps for individual estimates."""
from bisect import bisect_right
from pathlib import Path
from random import Random
from statistics import mean,median
import json
import sys
import geometry as g
from archive import check,Trials,sha
from census import interval,store


def speed(p):
    j = bisect_right([t for t,d in p],p[-1][0]-.05)-1
    if j<0:
        return 0.
    return (p[-1][1]-p[j][1])/(p[-1][0]-p[j][0])


def other(previous,current):
    """Both arguments end at information available at the cut."""
    t,d = current[-1]
    s = speed(current)
    v = speed(previous) if previous else 0.
    if min(v,s)<=0:
        return None
    end,offset = previous[-1]
    near = min(previous,key=lambda item:abs(item[1]-d))
    return dict(previous=g.clip(end-near[0]),linear=g.clip(-d/s),
                average=g.clip(2*(offset-d)/(s+v)))


def examples(rows,i,gate):
    projected = [(r[0],g.project(r,gate)[0]) for r in rows]
    last = []
    for k,a,b,_ in g.legs(rows):
        if b is None:
            continue
        for name,threshold in [('early',None),('near',.30),('last',.10)]:
            j = next((s for s in range(a,b) if rows[s][2]<3 and
                      (threshold is None or projected[s][1]>=-threshold)),None)
            if j is None:
                continue
            features = other(last,projected[a:j+1]) if k==21 else None
            yield dict(file=i,k=k,phase=name,cut=rows[j][0],remaining=rows[b][0]-rows[j][0],
                       predictions=features)
        last = projected[a:b+1]


def compare(items,constant):
    n = len(items)
    check(len({r['file'] for r in items})==n)
    summary = dict(n=n,fallback=sum(r['predictions'] is None for r in items))
    if n==0:
        return summary
    errors = {}
    for k in ('constant','cut','previous','linear','average'):
        values = [(0 if k=='cut' else (r['predictions'] or {}).get(k,constant))-r['remaining']
                  for r in items]
        e = list(map(abs,values))
        errors[k] = e
        summary[k] = dict(absolute=g.summary(e),bias=mean(values),worst=items[e.index(max(e))]['file'])
    good = n>=20
    for k in ('constant','previous'):
        diff = [a-b for a,b in zip(errors['average'],errors[k])]
        rng = Random(619)
        bounds = interval([sum(rng.choices(diff,k=n))/n for _ in range(5000)])
        summary['vs_'+k] = dict(mae_change=mean(diff),bounds=bounds)
        good = good and mean(diff)<=-.01 and bounds[1]<0 and (
            summary['average']['absolute']['p95']<=summary[k]['absolute']['p95'])
    summary['meets'] = good
    return summary


def measure(mode,cache,folder):
    check(mode in ('arrival-dev','arrival-test'))
    dev = mode.endswith('dev')
    data = Trials(cache)
    gate = g.reference(data)[0]
    points = [r for i in (range(1,63) if dev else range(63,187))
              for r in examples(list(data.rows(i)),i,gate)]
    out = dict(constants={})
    for name in ('early','near','last'):
        group = [r for r in points if r['phase']==name]
        val = (median(r['remaining'] for r in group) if dev else
               json.loads((folder/'arrival-dev.json').read_text())['constants'][name])
        out['constants'][name] = val
        out[name] = compare([r for r in group if r['k']==21],val)
    detail = folder/(mode+'-detail.json')
    store(detail,points)
    out['digest'] = sha(detail.read_bytes())
    out['primary'] = None if dev else out['early'].get('meets',False)
    store(folder/(mode+'.json'),out)
    print(mode,out['early']['n'],'eligible third legs, early comparison',out['primary'],flush=True)


if __name__=='__main__':
    measure(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
