"""Post hoc checks on the same observations. No selection or remediation of primary scores."""
from collections import defaultdict
from pathlib import Path
import csv
import hashlib
import json
import math
import numpy as np
from online import Monitor
import streams
import study
import watch


def variants(train,test,pred):
    mean,w,scale,_ = watch.fit(train)
    v = np.asarray(test)
    past = np.lib.stride_tricks.sliding_window_view(v[238:-10],13)
    ar = np.einsum('ni,i->n',past[:,:12]-mean,w)+mean
    for name,forecast in [('lstm',pred),('ar',ar),('last',v[249:-11])]:
        err = abs(v[250:-10]-forecast)/scale
        yield name,watch.ew(err,16)/watch.normalizer(err)


def run(cache,dev,results,folder):
    channels = []
    bank = defaultdict(list)
    base = results['control']
    proposed = results['candidate']
    span = int(proposed[6:])
    cut = results['metrics'][proposed]['cutoff']
    fieldcut = dev['measurements'][proposed]['cutoff']
    lock = json.loads((streams.ROOT/'sources.json').read_text())
    matched = transferred = 0
    examples = []
    collisions = defaultdict(list)
    delayed = []
    for name,(mission,n,events) in sorted(study.inventory(cache).items()):
        if mission!='SMAP':
            continue
        tr,te,pr = streams.stream(cache,name,mission,n,lock)
        index = len(channels)
        channels.append((name,n,events))
        collisions[hashlib.sha256(np.asarray(te,dtype='<f8').tobytes()).hexdigest()].append(name)
        a = watch.scores(tr,te,pr,(span,))
        for key in [proposed,base]:
            bank[key].append(watch.packets(a[key],index))
        for key,val in variants(tr,te,pr):
            bank['adaptive_'+key].append(watch.packets(val,index))
        agent = Monitor(tr,span,min(fieldcut,cut))
        pages = []
        for t,value in enumerate(te[:-10]):
            packet = agent.observe(value,pr[t-250] if t>=250 else None)
            if packet is not None:
                tick,when,score = packet
                if when!=t:
                    raise ValueError('Backdated announcement')
                pages.append(packet)
                if name=='E-1' and 4990<=when<=5040:
                    examples.append([tick,when,score])
                if score>=cut:
                    matched += 1
                    delayed.append((name,tick,when,score))
                transferred += score>=fieldcut
        for threshold in [cut,fieldcut]:
            expected = [(int(t),int(s)) for q,_,t,s in bank[proposed][-1] if q>=threshold]
            got = [(t,s) for t,s,q in pages if q>=threshold]
            if expected!=got:
                raise ValueError('Streaming mismatch on '+name)
    # Independent accounting in chronological order, separate from ranked selection.
    hits,wrong,repeat = {},0,0
    refs = {n:ev for n,_,ev in channels}
    for name,tick,when,score in delayed:
        match = next(((a,b) for a,b in refs[name] if a<=tick<=when<=b),None)
        if match is None:
            wrong += 1
        elif (name,match) in hits:
            repeat += 1
        else:
            hits[name,match] = when-match[0]
    expected = results['metrics'][proposed]['matched']
    checks = [len(hits),wrong,repeat,matched,sum(hits.values())/len(hits)]
    if checks!=[expected[k] for k in ['hits','false','repeats','pages','mean_delay']]:
        raise ValueError('Independent matching disagrees')
    with (folder/'notices.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['channel','peak','decision','score'])
        w.writerows(delayed)
    metrics = {}
    for rule,groups in bank.items():
        metrics[rule] = watch.assess(watch.ordered(groups),channels,47,True)[0]['matched']
    result = dict(scalar_match=matched,scalar_transferred=transferred,independent=checks,
                  duplicate_test_streams=[v for v in collisions.values() if len(v)>1],
                  examples=examples,controls=metrics)
    removed = {}
    # These prefixes are stress strata, not verified physical sensor groups.
    for prefix in sorted({k.split('-')[0] for k,n,events in channels}):
        take = [i for i,(k,n,ev) in enumerate(channels) if not k.startswith(prefix+'-')]
        cohort = [channels[i] for i in take]
        target = round(47/67*sum(len(ev) for k,n,ev in cohort))
        subset = {}
        for key in [proposed,base]:
            blocks = []
            for j,i in enumerate(take):
                packets = bank[key][i].copy()
                packets[:,1] = j
                blocks.append(packets)
            r = watch.assess(watch.ordered(blocks),cohort,target,True)[0]
            subset[key] = {a:r['matched'][a] for a in ('hits','events','false','exposure','mean_delay')}
            subset[key]['target'] = target
            subset[key]['reachable'] = r['reachable']
        removed[prefix] = subset
    result['leave_prefix_out'] = removed
    return result


if __name__=='__main__':
    import sys
    folder = Path(sys.argv[1])
    result = run(folder/'cache',json.loads((folder/'dev.json').read_text()),
                 json.loads((folder/'test.json').read_text()),folder)
    study.dump(folder/'challenge.json',result)
    print(result['independent'],result['examples'])
