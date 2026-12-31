"""Retrospective operating curves and grouped uncertainty for the archived detector results."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import streams
import study
import watch
import challenge


def run(cache,dev,original):
    channels = []
    bank = defaultdict(list)
    lock = json.loads((streams.ROOT/'sources.json').read_text())
    c,b = dev['candidate'],dev['controls']
    for name,(mission,n,events) in sorted(study.inventory(cache).items()):
        if mission!='SMAP':
            continue
        tr,te,pr = streams.stream(cache,name,mission,n,lock)
        a = watch.scores(tr,te,pr,(16,))
        for key in [c,b,'lstm105','lstm8']:
            bank[key].append(watch.packets(a[key],len(channels)))
        for key,signal in challenge.variants(tr,te,pr):
            if key=='lstm':
                bank['adaptive_lstm'].append(watch.packets(signal,len(channels)))
        channels.append((name,n,events))
    curves,rows,delays = {},{},{}
    for key,blocks in bank.items():
        pages = watch.ordered(blocks)
        ids,onsets = watch.label_pages(pages,channels)
        outcomes = []
        for target in list(range(10,66,5))+[47,67]:
            end = watch.boundary(ids,target)
            if end is None:
                continue
            score,ledger,times = watch.account(pages[:end],ids[:end],onsets,channels,True)
            if target==47:
                rows[key],delays[key] = ledger,times
            outcomes.append(score)
        curves[key] = sorted(outcomes,key=lambda x:x['hits'])
    strata = defaultdict(list)
    for i,(k,_,_) in enumerate(channels):
        strata[k.split('-')[0]].append(i)
    def cluster(k):
        return np.stack([rows[k][groups].sum(axis=0) for groups in strata.values()])
    out = dict(curves=curves,prefixes=len(strata),comparisons={})
    for k in [b,'adaptive_lstm']:
        out['comparisons'][k] = dict(channel=study.differences(rows[c],rows[k],delays[c],delays[k]),
                                     prefix=study.differences(cluster(c),cluster(k),delays[c],delays[k]))
    if out['comparisons'][b]['channel']!=original['paired']:
        raise ValueError('Primary evidence changed')
    return out


if __name__=='__main__':
    import sys
    folder = Path(sys.argv[1])
    d = run(folder/'cache',json.loads((folder/'dev.json').read_text()),
            json.loads((folder/'test.json').read_text()))
    study.dump(folder/'sensitivity.json',d)
    print('Strata',d['prefixes'])
