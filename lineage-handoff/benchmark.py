"""Paired fault trials. One local agent at a time, no third-party tool side effects."""
import csv
from collections import defaultdict
import json
import math
from pathlib import Path
import random
from statistics import mean, median
import sys
import tempfile
import time

import cases
import handoff
import ledger
import oracle
import sources

MODES = ('preflight','snapshot','item','scan','indexed')
TOTALS = ('eligible','complete','released','incorrect','duplicate','false_block','unresolved',
          'calls','plans','attempts','lookups')
TIMING = ('wall_ms','cpu_ms','plan_ms','first_ms')


def episode(directory, intent, rows, allowed, items, update, permit, faults, mode, expected):
    path = Path(directory)/'queue.sqlite'
    ledger.refresh(path, rows, allowed, 0)
    plan = handoff.dispatch(path, 'plan', intent, items)
    if plan['status'] != 'planned':
        raise RuntimeError('Plan not acknowledged')
    revision = ledger.refresh(path,update,permit,1) if update is not None else 1
    result = handoff.recover(path,intent,policy=mode,faults=faults)
    verdict = oracle.judge(path,intent,expected,result,revision)
    calls = [plan]+result['calls']
    kinds = [c['tool'] for c in calls]
    return dict(**verdict, status=result['status'], calls=len(calls), plans=1,
                lookups=kinds.count('receipt'), attempts=kinds.count('enqueue'),
                wall_ms=sum(c['wall_ns'] for c in calls)/1e6, cpu_ms=sum(c['cpu_us'] for c in calls)/1e3,
                plan_ms=plan['wall_ns']/1e6, first_ms=calls[1]['wall_ns']/1e6)


def evaluate(folder,hosts):
    records = []
    rng = random.Random(441)
    seen = set()
    for family, i, rows, allowed, items, changed, new in cases.cases(hosts):
        parents = {x.split('-')[0] for x in items}
        if len(parents)!=2 or seen.intersection(parents):
            raise ValueError('Disjoint pairs required')
        seen.update(parents)
        for mutation in (False, True):
            current, grants = (changed,new) if mutation else (rows,allowed)
            wanted = oracle.expected(rows,current,grants,items)
            if bool(wanted) != (not mutation or family in cases.NAMES[:6]):
                raise ValueError('Unexpected status in independent reference')
            for schedule, faults in cases.SCHEDULES.items():
                key = 'intent-%d-%d-%s' % (i,mutation,schedule)
                modes = list(MODES)
                rng.shuffle(modes)
                for mode in modes:
                    with tempfile.TemporaryDirectory(dir=folder) as tmp:
                        trial = episode(tmp,key,rows,allowed,items,current if mutation else None,
                                        grants,faults,mode,wanted)
                    records.append(dict(family=family,task=i,changed=int(mutation),
                                        schedule=schedule,mode=mode,**trial))
        if (i+1)%4==0:
            print('Adjudicated',len(records),'local episodes',flush=True)
    if len(seen)!=96 or len(records)!=1920:
        raise ValueError('Incomplete population')
    return records


def measure(records):
    vals = {k:sum(r[k] for r in records) for k in TOTALS}
    return dict(total=len(records),**vals)


def bootstrap(observations):
    rng = random.Random(1933)
    n = len(observations)
    draws = sorted(sum(rng.choices(observations,k=n))/n for _ in range(5000))
    return dict(estimate=mean(observations),low=draws[124],high=draws[4874])


def quantify(rows):
    table = {}
    for mode in MODES:
        data = [r for r in rows if r['mode']==mode]
        summary = table[mode] = {}
        for label,cohort in [('unchanged',0),('changed',1)]:
            group = [r for r in data if r['changed']==cohort]
            summary[label] = measure(group)
        summary['families'] = {k:measure([r for r in data if r['changed'] and r['family']==k])
                               for k in cases.NAMES}
        summary['schedules'] = {k:measure([r for r in data if r['changed'] and r['schedule']==k])
                                for k in cases.SCHEDULES}
    comparisons = {}
    a = table['indexed']
    for mode,b in table.items():
        delta = []
        for fam in cases.NAMES:
            x,y = a['families'][fam],b['families'][fam]
            if x['total']!=y['total'] or x['total']!=16:
                raise ValueError('Broken pairing')
            delta.append((x['complete']-y['complete'])/16)
        comparisons[mode] = bootstrap(delta)
    score = a['changed']
    scan = table['scan']['changed']
    gates = dict(nominal=a['unchanged']['complete']==192,
                 correct=score['complete']==192 and all(score[k]==0 for k in
                          ('incorrect','duplicate','false_block','unresolved')),
                 margin=all(comparisons[k]['estimate']>=.2 and comparisons[k]['low']>0
                            for k in ('snapshot','preflight')),
                 strongest=score['calls']<=scan['calls'] and score['complete']>=scan['complete'])
    return dict(results=table,differences=comparisons,gates=gates,passes=all(gates.values()))


def costs(data):
    by_mode = {}
    for key in MODES:
        cohort = [r for r in data if r['mode']==key and r['changed']]
        stats = by_mode[key] = {}
        for k in TIMING:
            vals = sorted(r[k] for r in cohort)
            stats[k] = dict(median=median(vals),p95=vals[math.ceil(.95*len(vals))-1],mean=mean(vals))
    return by_mode


def scale(folder,hosts):
    import sqlite3
    rows,grants,ids = [],[],[]
    for i,(star,events) in enumerate(hosts.items()):
        root = cases.group(star)
        grants.append(root)
        for event in events:
            item = root+'-event'+str(event)
            rows.append(('archive',root,item,root,('train','test','validation')[i%3]))
        ids.append(item)
    times,counts = defaultdict(list),defaultdict(list)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        file = Path(tmp)/'scale.sqlite'
        for i in range(2):
            t = time.monotonic_ns()
            ledger.refresh(file,rows,grants,i)
            times[['create','rebuild'][i]].append((time.monotonic_ns()-t)/1e6)
        size = file.stat().st_size
        with ledger.database(file) as db:
            plan = list(db.execute('EXPLAIN QUERY PLAN SELECT 1 FROM items WHERE root=? AND part=? LIMIT 1',
                                   (grants[0],'test')))
            if not any('conflicts' in line[3] for line in plan):
                raise ValueError('Missing sibling index')
        for j in range(12):
            selection = [ids[j],ids[-j-1]]
            for mode in (('indexed','scan') if j%2 else ('scan','indexed')):
                intent = mode+str(j)
                ledger.plan(file,intent,selection)
                t = time.monotonic_ns()
                with ledger.database(file) as db:
                    decision = ledger.enqueue(db,intent,mode)
                times[mode].append((time.monotonic_ns()-t)/1e6)
                if decision['status'] != 'queued':
                    raise ValueError('Lost coverage at scale')
                counts[mode].append(decision['probes'])
        with ledger.database(file) as db:
            for j in range(12):
                entries = list(db.execute('SELECT payload FROM queue WHERE id IN (?,?)',
                                          ('indexed'+str(j),'scan'+str(j))))
                if len(entries)!=2 or entries[0]!=entries[1]:
                    raise ValueError('Mismatch at scale')
    stats = dict(items=len(rows),sources=len(hosts),probes=counts,
                 passes=sum(counts['indexed'])<=.10*sum(counts['scan']))
    return stats,dict(snapshot_bytes=size,ms=times,query_plan=plan,sqlite=sqlite3.sqlite_version)


def run(folder):
    hosts = sources.groups(folder/'cache')
    rows = evaluate(folder,hosts)
    with (folder/'episodes.csv').open('x',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    outcome = quantify(rows)
    outcome['scale'],timings = scale(folder,hosts)
    timings['changed'] = costs(rows)
    for name,entry in [('result',outcome),('timings',timings)]:
        (folder/(name+'.json')).write_text(json.dumps(entry,sort_keys=True,indent=2)+'\n')
    return outcome


if __name__ == '__main__':
    result = run(Path(sys.argv[1]))
    print(result['gates'],result['scale']['passes'])
