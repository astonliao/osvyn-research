"""Separate development and held-out replay. Threshold selection never sees the second mission."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import numpy as np
import streams
import watch

HERE = Path(__file__).resolve().parent


def dump(where,data):
    where.write_text(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+'\n')


def inventory(cache):
    path = cache/'labels.csv'
    if not path.exists():
        raw = streams.get(streams.LABELS)
        if raw!=streams.get(streams.BASE+'labeled_anomalies.csv'):
            raise ValueError('Mirror and author references disagree')
        streams.catalog(raw)
        path.write_bytes(raw)
    return streams.catalog(path.read_bytes())


def packet_bank(cache,mission,spans):
    lock = json.loads((HERE/'sources.json').read_text())
    meta = inventory(cache)
    if set(lock)!=set(meta):
        raise ValueError('Source inventory')
    channels = []
    bank = defaultdict(list)
    for name,(m,length,events) in sorted(meta.items()):
        if m!=mission:
            continue
        x,y,p = streams.stream(cache,name,m,length,lock)
        scores = watch.scores(x,y,p,spans)
        for k,v in scores.items():
            bank[k].append(watch.packets(v,len(channels)))
        channels.append((name,length,events))
    return channels,bank


def development(cache):
    channels,bank = packet_bank(cache,'MSL',(4,8,16))
    stats = {}
    for name,blocks in bank.items():
        stats[name] = watch.assess(watch.ordered(blocks),channels,25,False)[0]
    def select(names):
        valid = [n for n in names if stats[n]['reachable']]
        if not valid:
            raise ValueError('No eligible development rule')
        return min(valid,key=lambda n:(stats[n]['matched']['false'],
                                       stats[n]['matched']['mean_delay'],n))
    return dict(controls=select(watch.BASE),candidate=select(['median4','median8','median16']),
                channels=len(channels),measurements=stats)


def differences(a,b,da,db):
    random = np.random.default_rng(914)
    ix = random.integers(len(a),size=(2000,len(a)))
    def reduce(t):
        return np.array([t[i].sum(axis=0) for i in ix])
    x,y = reduce(a),reduce(b)
    if not np.array_equal(x[:,:2],y[:,:2]):
        raise ValueError('Mismatched exposure')
    common = sorted(set(da)&set(db))
    vals = [da[i]-db[i] for i in common]
    def interval(v):
        return np.quantile(v,[.025,.975]).tolist()
    valid = (x[:,3]>0)&(y[:,3]>0)
    return dict(false_per_day=interval(1440*(x[:,2]-y[:,2])/x[:,0]),
                unmatched_per_day=interval(1440*(x[:,6]-y[:,6])/x[:,0]),
                delay=interval(x[valid,5]/x[valid,3]-y[valid,5]/y[valid,3]),
                recall=interval((x[:,3]-y[:,3])/x[:,1]),valid_delay_draws=int(sum(valid)),
                common=len(common),mean_common_change=float(np.mean(vals)) if vals else None,
                median_common_change=float(np.median(vals)) if vals else None)


def evaluate(cache,dev):
    candidate,control = dev['candidate'],dev['controls']
    span = int(candidate[6:])
    channels,bank = packet_bank(cache,'SMAP',(span,))
    stats,by_channel,delays = {},{},{}
    for rule,blocks in bank.items():
        cut = dev['measurements'][rule]['cutoff']
        stats[rule],by_channel[rule],delays[rule] = watch.assess(
            watch.ordered(blocks),channels,47,True,cut)
    a,b = stats[candidate],stats[control]
    comparison = differences(by_channel[candidate],by_channel[control],
                             delays[candidate],delays[control])
    x,y = a['matched'],b['matched']
    exposure = sum(length-260 for _,length,_ in channels)
    if (len(channels),exposure,x['events'])!=(53,413837,67):
        raise ValueError('Coverage check failed')
    tests = dict(matched=a['reachable'] and b['reachable'],
                 fewer=x['false']<=.8*y['false'] and x['false']<y['false'],
                 interval=comparison['false_per_day'][1]<0,
                 delay=x['mean_delay'] is not None and y['mean_delay'] is not None and
                       x['mean_delay']-y['mean_delay']<=5,
                 burden=x['unmatched']<=y['unmatched'],
                 transfer=a['transferred']['hits']>=.8*b['transferred']['hits'])
    names = [name for name,_,_ in channels]
    ledger = {r:{name:row.tolist() for name,row in zip(names,by_channel[r])} for r in bank}
    return dict(candidate=candidate,control=control,metrics=stats,paired=comparison,
                gates=tests,passes=all(tests.values()),channel_ledger=ledger)


if __name__=='__main__':
    import sys
    cmd = sys.argv[1]
    cache,folder = map(Path,sys.argv[2:])
    if cmd=='dev':
        dev = development(cache)
        dump(folder/'dev.json',dev)
        print('Development selected',dev['candidate'],dev['controls'])
        for k,v in dev['measurements'].items():
            print(k,v['reachable'],v['matched']['false'],v['matched']['mean_delay'])
    elif cmd=='test':
        dev = json.loads((folder/'dev.json').read_text())
        result = evaluate(cache,dev)
        dump(folder/'test.json',result)
        print(result['gates'])
    else:
        raise SystemExit('Use dev or test')
