"""Unmodified counter events, terminal inference and strict sequential evidence are distinct."""
import argparse
import csv
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import mean,median

from archive import check,Trials,sha


@dataclass(frozen=True)
class Event:
    time: float
    count: int
    row: int
    inferred: bool=False


def validate(rows):
    check(rows and all(len(r)==5 and all(map(math.isfinite,r)) and r[4]==int(r[4])
                       for r in rows),'invalid trajectory')
    check(all(a[0]<=b[0] for a,b in zip(rows,rows[1:])),'reversed clock')


def wraps(rows,infer):
    """Reimplement the counter rule from the cited supplement, without editing a trajectory."""
    validate(rows)
    last = rows[-1]
    extra = bool(infer and last[4]==21 and last[2]<3)
    states = [Event(r[0],int(r[4]),i) for i,r in enumerate(rows)]
    if extra:
        states.append(Event(last[0],22,len(rows),True))
    return [b for a,b in zip(states,states[1:]) if (b.count-1)%7-(a.count-1)%7==-6]


def strict(rows):
    """Return all intervals bounded by observed wraps with complete intermediate unit increments."""
    validate(rows)
    events,intervals = [],[]
    start = None
    for j in range(1,len(rows)):
        a,b = rows[j-1],rows[j]
        if a[4]==b[4]:
            continue
        if a[4]+1!=b[4] or a[0]>=b[0]:
            start = None
            continue
        if a[4]%7==0:
            event = Event(b[0],int(b[4]),j)
            events.append(event)
            if start is not None and event.count-start.count==7:
                intervals.append((start,event))
            start = event
    return events,intervals


def blocks(intervals,k):
    result = []
    for i in range(len(intervals)-k+1):
        group = intervals[i:i+k]
        if any(a[1]!=b[0] for a,b in zip(group,group[1:])):
            continue
        elapsed = sum(b.time-a.time for a,b in group)
        result.append((elapsed,any(a.inferred or b.inferred for a,b in group)))
    return result


def one(rows):
    official = wraps(rows,True)
    measured = wraps(rows,False)
    events,intervals = strict(rows)
    stats = {}
    for k in [1,3]:
        for name,edges in [('supplement',list(zip(official,official[1:]))),
                           ('observed',list(zip(measured,measured[1:]))),('ordered',intervals)]:
            raw = blocks(edges,k)
            kept = [(t,h) for t,h in raw if 5*k<=t<=10*k]
            stats[f'{name}{k}'] = dict(raw=len(raw),times=[t for t,_ in kept],
                                       added=sum(h for _,h in kept),inferred_raw=sum(h for _,h in raw))
    return dict(rows=len(rows),inferred=bool(official and official[-1].inferred),end=int(rows[-1][4]),
                wraps=len(measured),ordered_wraps=len(events),stats=stats,
                discontinuities=sum(b[4]-a[4] not in (0.,1.) for a,b in zip(rows,rows[1:])),
                duplicate_ticks=sum(a[0]==b[0] for a,b in zip(rows,rows[1:])))


def independent(rows):
    """Congruence and adjacent transition times, no synthetic row or dataframe operations."""
    ticks = []
    for i in range(1,len(rows)):
        if rows[i-1][4]%7==0 and rows[i][4]%7==1:
            ticks.append(rows[i][0])
    inferred = rows[-1][4]==21 and rows[-1][2]<3
    result = {}
    for k in (1,3):
        for mode in ('observed','supplement'):
            clock = ticks+([rows[-1][0]] if mode=='supplement' and inferred else [])
            result[mode+str(k)] = [clock[i+k]-t for i,t in enumerate(clock[:-k])
                                    if 5*k<=clock[i+k]-t<=10*k]
    return result


def audit(rows):
    outcome = one(rows)
    for k,reference in independent(rows).items():
        actual = outcome['stats'][k]['times']
        check(len(reference)==len(actual) and
              all(abs(x-y)<1e-10 for x,y in zip(reference,actual)),'counter check failed')
    return outcome


def load(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        reader = csv.DictReader(f)
        keys = ['t','px','py','pz','acc_gate_idx']
        check(reader.fieldnames and set(keys)<=set(reader.fieldnames) and
              len(set(reader.fieldnames))==len(reader.fieldnames),'missing or duplicate field')
        return [tuple(float(r[k]) for k in keys) for r in reader]


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('trajectory')
    args = p.parse_args()
    print(json.dumps(audit(load(args.trajectory)),indent=2,allow_nan=False))
