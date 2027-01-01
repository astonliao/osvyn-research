"""Verify scope and ranking without the original distance, ranking, resampling or optimizer code."""
from pathlib import Path
import hashlib
import itertools
import json
import sys

import numpy as np
from source import catalog, parts, images, check


def read(file):
    return json.loads(file.read_text())


def score(query,gallery,kind):
    x,y = query.astype(float),gallery.astype(float)
    if kind=='rgb':
        return np.sqrt(np.mean((x-y)**2,axis=(1,2,3)))
    total = 0
    for h,w in itertools.product(range(0,24,4),range(0,36,4)):
        p,q = x[h:h+4,w:w+4],y[:,h:h+4,w:w+4]
        u,v = p.mean((0,1)),q.mean((1,2))
        cov = (p*q).mean((1,2)) - u*v
        luminosity = 1 - (u-v)**2/(u**2+v**2+6.5025)
        texture = (2*cov+58.5225)/(p.var((0,1))+q.var((1,2))+58.5225)
        total += np.sum(1-luminosity*texture,axis=1)
    return np.sqrt(np.maximum(0,total/162))


def audit(cache,directory,phase):
    root = directory/phase
    saved = read(directory/(phase+'.json'))
    edits = np.load(root/'edits.npy',allow_pickle=False)
    check(saved['images']==hashlib.sha256(edits.tobytes()).hexdigest())
    table = catalog()
    splits = parts(table)
    ids = [r[0] for r in table]
    targets = [j-1 for j,r in enumerate(table) if r[1]=='Mask' and splits[j]==phase]
    check(all(ids[j]==ids[j+1] for j in targets))
    check(len(targets)*24==len(edits))
    gallery = np.stack([np.asarray(x) for x in images(cache)])
    check(len(edits)==saved['probes'])
    records = set()
    for mode in ['structure','rgb']:
        for arm in ['base','all']:
            logged = read(root/f'{mode}-{arm}-log.json')
            check(len(logged)==2*len(edits))
            allowed = [j for j,r in enumerate(table) if (arm=='all' or r[1]=='001') and
                       (phase=='test' or splits[j]!='test')]
            ranking = [[] for _ in range(4)]
            seen = set()
            for i,e in enumerate(logged):
                source = ids[targets[i//2%len(targets)]]
                same = i%2==0
                check(e['root']==source)
                check(e['scope']==same and e['edit']==i//2)
                top = e['nearest']
                check(len(set(top))==6 and all(j in allowed and (same or ids[j]!=source) for j in top))
                check((ids[top[0]]==source)==e['matching'])
                d = e['distances']
                if i//2 in range(0,len(edits),len(targets)):
                    a = [j for j in allowed if same or ids[j]!=source]
                    dist = score(edits[i//2],gallery[a],mode)
                    best = np.argsort(dist,kind='stable')[:6]
                    check(top==[a[k] for k in best])
                    np.testing.assert_allclose(d,dist[best],rtol=1e-9,atol=1e-10)
                    records.add((mode,arm,i))
                other = next(v for j,v in zip(top,d) if ids[j]!=ids[top[0]])
                metrics = [d[0]]+[d[0]/v if v else 1. for v in [d[1],sum(d[1:])/5,other]]
                check(metrics==e['key'] and e['tie'] not in seen)
                seen.add(e['tie'])
                for k,v in enumerate(metrics):
                    ranking[k].append((v,e['tie'],i))
            for j,method in enumerate(['absolute','file','five','group']):
                winners = {i for _,_,i in sorted(ranking[j])[:len(edits)]}
                check(winners=={i for i,r in enumerate(logged) if r['selected'][j]})
                counts = saved[mode][arm]['methods'][method]
                check(sum(logged[i]['matching'] for i in winners)==counts['correct'])
                check(sum(i%2 for i in winners)==counts['absent'])
                check(counts['wrong']==len(edits)-counts['correct']-counts['absent'])
                if j==3 and arm=='all':
                    proof = read(root/f'{mode}-proof.json')
                    check({logged[i]['tie'] for i in winners}==set(proof['selected']))
                    edges = set(tuple(r) for r in read(root/f'{mode}-links.json'))
                    check(all(tuple(p) in edges for p in proof['yes']))
                    check(not any(tuple(p) in edges for p in proof['no']))
                    check(len(proof['yes'])+len(proof['no'])==saved[mode][arm]['proof']['disclosed'])
    check(len(records)==192)
    print('Independent check',phase,16,'rankings',len(records),'full-gallery distance rows',flush=True)


if __name__=='__main__':
    audit(sys.argv[1],Path(sys.argv[2]),sys.argv[3])
