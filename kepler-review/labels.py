"""Second application of frozen scores. No refitting, relabeling or selection on future status."""
from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
from urllib.parse import urlencode

import numpy as np

import data
import revisions


def signals(folder):
    name = 'val-00000-of-00001'
    raw = data.fetch(folder/'curves',name,json.loads((data.ROOT/'sources.json').read_text())[name])
    # Only retained calibration stars. Require exact identity and row alignment.
    with np.load(folder/'fit/validation.npz',allow_pickle=False) as z:
        lookup = {tuple(key):(tag,s) for key,tag,s in zip(z['ids'],z['labels'],z['p'].mean(0))}
    p = 0
    for key,tag,g,l,period in data.records(raw):
        n = struct.unpack_from('<Q',raw,p)[0]
        start = p+12
        p += n+16
        if key not in lookup:
            continue
        values = {k:v for _,entry in data.fields(data.one(raw[start:start+n],1))
                  for (_,k),(_,v) in [list(data.fields(entry))]}
        def item(k):
            return struct.unpack('<f',data.one(data.one(values[k],2),1))[0]
        epoch,snr = item(b'tce_time0bk'),item(b'tce_model_snr')
        label,score = lookup.pop(key)
        if tag!=data.LABELS[label] or not np.isfinite([epoch,snr,score,period]).all() or period<=0:
            raise ValueError('Invalid input')
        yield (key,tag,period,epoch),snr,score
    if lookup:
        raise ValueError('Saved prediction without a signal')


def percentile(x):
    u,count = np.unique(x,return_counts=True)
    return (count.cumsum()-.5*count)[np.searchsorted(u,x)]/len(x)


def orders(events,q,snr):
    ids,idx = np.unique([k for (k,_),*r in events],return_inverse=True)
    y = np.array([tag=='PC' for _,tag,_,_ in events])
    discordance = np.where(y,1-q,q)
    byclass = np.zeros(len(q))
    for mask in [y,~y]:
        byclass[mask] = percentile(discordance[mask])
    ranks = {}
    for name,v in dict(disagreement=discordance,uncertainty=-abs(q-.5),weak_snr=-snr,
                       class_percentile=byclass).items():
        group = np.full(len(ids),-np.inf)
        np.maximum.at(group,idx,v)
        ranks[name] = np.lexsort((ids,-group))
    return ids,idx,ranks


def intervals(ranks,flagged,cap):
    rng = np.random.default_rng(892)
    n = len(flagged)
    scores = {k:[] for k in ranks}
    for _ in range(100):
        copies = rng.multinomial(n,np.full(n,1/n),size=50)
        for k,order in ranks.items():
            cum = np.minimum(cap,np.cumsum(copies[:,order],axis=1))
            kept = np.diff(cum,axis=1,prepend=0)
            scores[k].extend((kept@flagged[order]).tolist())
    return {k:np.quantile(np.subtract(scores['disagreement'],v),[.025,.975]).tolist()
            for k,v in scores.items()}


def estimate(events,ids,idx,ranks,others,eps,phase):
    links = revisions.align(events,others,eps,phase)
    cap = len(ids)//10
    f = np.zeros((len(ids),4),dtype=bool)
    for i,row,link in zip(idx,events,links):
        if link=='ambiguous':
            f[i,3] = True
        elif link is not None:
            f[i,2] = True
            pc = row[1]=='PC'
            if pc!=(link=='CANDIDATE'):
                f[i,int(pc)] = True
    flagged = f[:,:2].any(1).astype(int)
    def counts(which):
        a,b,c,d = f[which].sum(0).tolist()
        return dict(stars=int(len(which)),to_candidate=a,from_candidate=b,matched=c,
                    any_ambiguous=d,flagged=int(flagged[which].sum()))
    queues = {k:counts(v[:cap]) for k,v in ranks.items()}
    best = queues['disagreement']
    ci = intervals(ranks,flagged,cap)
    reliable = bool(best['to_candidate'] and best['from_candidate'])
    for k,v in queues.items():
        v['yield'] = v['flagged']/cap
        v['difference'] = best['flagged']-v['flagged']
        v['paired_interval'] = ci[k]
        if k!='disagreement' and (v['difference']<3 or ci[k][0]<=0):
            reliable = False
    return dict(eligible=counts(np.arange(len(ids))),queues=queues,
                union=counts(np.unique(np.concatenate([a[:cap] for a in ranks.values()]))),
                passes=reliable)


def compare(folder,raw):
    samples = list(signals(folder))
    events,snr,q = zip(*samples)
    ids,idx,ranks = orders(events,np.asarray(q),np.asarray(snr))
    others = defaultdict(list)
    for row in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))):
        label = row['koi_pdisposition']
        if label not in ('CANDIDATE','FALSE POSITIVE'):
            continue
        try:
            p,t = float(row['koi_period']),float(row['koi_time0bk'])
        except ValueError:
            continue
        if np.isfinite(p) and p>0 and np.isfinite(t):
            others[int(row['kepid'])].append((row['kepoi_name'],p,t,label))
    return dict(archive=hashlib.sha256(raw).hexdigest(),discovery=revisions.compare(folder,raw),
                calibration=estimate(events,ids,idx,ranks,others,.0001,.01),
                sensitivity=estimate(events,ids,idx,ranks,others,.001,.02))


if __name__=='__main__':
    url = 'https://exoplanetarchive.ipac.caltech.edu/TAP/sync?'+urlencode(dict(query=revisions.QUERY,format='csv'))
    raw = subprocess.check_output(['curl','-qfsSL','--max-time','60','--max-filesize','1600000',
                                   '--proto','=https',url])
    result = compare(Path(sys.argv[1]),raw)
    print(json.dumps(result,indent=2,sort_keys=True))
    if result!=json.loads((data.ROOT/'labels.json').read_text()):
        raise SystemExit('Archive or results differ from the secondary study.')
