"""Post-lock replication and exact whole-scan deletion stress. No changes to trained models."""
from pathlib import Path
import json
import math
import sys
import numpy as np
from deletions import profile
from intake import check
from inputs import load
from learner import predict,ARMS
from export import ranks
from scans import save
import froc


def assign(data):
    labels = []
    for _,_,row,refs,_ in data:
        a,b = (r.tolist() for r in refs)
        owner = [[] for _ in a]
        false = []
        for i,point in enumerate(row[:,:3].tolist()):
            assigned = False
            for j,ref in enumerate(a):
                if math.dist(point,ref[:3])*2<ref[3]:
                    assigned = True
                    owner[j].append(i)
            if not assigned:
                for x,y,z,d in b:
                    if math.dist(point,(x,y,z))*2<(10 if d==-1 else d):
                        break
                else:
                    false.append(i)
        labels.append((owner,false))
    return labels


def rederive(data,labels,scores):
    start = 0
    out = []
    for (person,i,row,refs,_),(owner,false) in zip(data,labels):
        local = scores[start:start+len(row)].astype(float).tolist()
        start += len(row)
        cut = sorted(local,reverse=True)[100] if len(row)>100 else -math.inf
        pos = [max((local[j] for j in group if local[j]>cut),default=-math.inf) for group in owner]
        neg = [local[j] for j in false if local[j]>cut]
        out.append(froc.Evidence(person,i,refs[0][:,3],np.array(pos),np.array(neg),
                                 sum(s>cut for s in local),len(row)))
    check(start==len(scores))
    return out


def replicate(arm):
    """Count all threatening false marks by scan, then weight the threats for every positive."""
    cohort = sorted(arm,key=lambda r:r.person)
    check(len({r.person for r in cohort})==len(cohort))
    target = np.concatenate([r.best for r in cohort])
    threats = np.array([len(r.false)-np.searchsorted(np.sort(r.false),target,side='left')
                        for r in cohort],dtype='int32')
    count = len(cohort)
    rng = np.random.default_rng(873)
    weights = np.zeros((5001,count),dtype='int32')
    draws = rng.integers(count,size=(5000,count))
    np.add.at(weights,(np.arange(5000)[:,None],draws),1)
    weights[-1] = 1
    prevalence = np.repeat(weights,[len(r.best) for r in cohort],axis=1)
    total = np.einsum('ij,jk->ik',weights,threats)
    base = prevalence.sum(axis=1)
    check(min(base)>0)
    values = np.zeros((5001,8))
    hits = []
    for k,budget in enumerate((.125,.25,.5,1.,2.,4.,8.)):
        match = (total<=budget*count)&np.isfinite(target)
        values[:,k] = (match*prevalence).sum(axis=1)/base
        hits.append(match[-1])
    values[:,7] = values[:,:7].mean(axis=1)
    return values,np.array(hits),threats.sum(axis=0)


def review(source,models,dest):
    def read(n):
        return json.loads((models/(n+'.json')).read_text())
    saved,dev,training = map(read,('test','development','train'))
    data = load(source/'input',source/'blocks','held')
    labels = assign(data)
    lengths = [len(row) for _,_,row,_,_ in data]
    scores = {arm:predict(models,data,arm,training['arms'])[0][:,:,dev['choices'][arm]].mean(axis=0)
              for arm in ARMS}
    main = {a:froc.score(data,x) for a,x in scores.items()}
    samples = froc.bootstrap(main)
    decisions = {}
    for name,x in scores.items():
        other = rederive(data,labels,x)
        for a,b in zip(main[name],other):
            check(a.kept==b.kept and np.array_equal(a.best,b.best) and np.array_equal(a.false,b.false))
        v,hit,threat = replicate(other)
        check(np.array_equal(v[:-1],samples[name]) and hit.sum(axis=1).tolist()==saved['arms'][name]['hit'])
        coded = rederive(data,labels,ranks(x,lengths))
        rank_v,rank_hit,rank_threat = replicate(coded)
        check(np.array_equal(v,rank_v) and np.array_equal(hit,rank_hit) and np.array_equal(threat,rank_threat))
        decisions[name] = hit
        print('Confirmed scalar assignment and integer ranks on 5000 paired draws for',name,flush=True)
    a,b = 'sphere','multiview'
    yes,no = decisions[a],decisions[b]
    loss = no[3]&~yes[3]
    ordering = sorted(range(len(data)),key=lambda j:data[j][0])
    available = np.array([bool(g) for i in ordering for g in labels[i][0]])
    capped = np.isfinite(np.concatenate([main[a][j].best for j in ordering]))
    removed = dict(missing_candidate=int((loss&~available).sum()),strict_cap=int((loss&available&~capped).sum()),
                   below_budget=int((loss&capped).sum()),recovered=[int((loss&z).sum()) for z in yes])
    check(sum(removed[k] for k in ('missing_candidate','strict_cap','below_budget'))==int(loss.sum())==12)
    _,blend,_ = replicate(rederive(data,labels,(scores[a]+scores[b])/2))
    joint = dict(hit=blend.sum(axis=1).tolist(),restored=int((blend[3]&loss).sum()),
                 additional_misses=int((yes[3]&~blend[3]).sum()),added=int((~yes[3]&blend[3]).sum()))
    curve = profile(main[a],main[b])
    save(dest,dict(loss=removed,blend=joint,draws=5000,arms=len(ARMS),scans=len(data),
                   reachable=int(available.sum()),after_cap=int(capped.sum()),deletions=curve))
    print('Verified exact whole-scan deletion minima and replayed witnesses',len(curve),flush=True)


if __name__=='__main__':
    source,models,dest = map(Path,sys.argv[1:])
    review(source,models,dest)

