"""Verify the follow-up from per-seed predictions, independent of the model and evaluation modules."""
from collections import Counter, defaultdict
import hashlib
import data
import json
import math
from pathlib import Path
from statistics import mean
import sys
import numpy as np


def require(ok, what):
    if not ok:
        raise ValueError('Intervention discrepancy: '+what)


def rescale(score, intercept, slope):
    q = max(1e-12,min(1-1e-12,score))
    s = intercept+slope*math.log(q/(1-q))
    return 1/(1+math.exp(-min(60,max(-60,s))))


def ranking(pairs):
    # Count pairwise wins by scanning ties from low to high. Group AP at equal scores.
    seen, wins, count = 0, 0., Counter()
    for p,hit in pairs:
        count[p,hit] += 1
    points = sorted({p for p,hit in pairs})
    for p in points:
        wins += count[p,True]*(seen+count[p,False]/2)
        seen += count[p,False]
    correct, total, numer = 0, 0, 0.
    for p in reversed(points):
        correct += count[p,True]
        total += count[p,True]+count[p,False]
        numer += count[p,True]*correct/total
    return wins/(seen*correct),numer/correct


def partitions(cache,report):
    absent = {k for split in ['val','test'] for k,_ in data.read(cache,split,True)}
    groups = {'challenge':[], 'validation':[], 'fit':[]}
    for key,label,_,_,_ in data.read(cache,'train'):
        if key[0] in absent or label=='UNK':
            continue
        prefix = hashlib.sha256(f'kic-v1/{key[0]}'.encode()).hexdigest()[:16]
        name = {0:'challenge',1:'validation'}.get(int(prefix,16)%5,'fit')
        groups[name].append((list(key),label=='PC'))
    total = set()
    for name,rows in groups.items():
        stars = {key[0] for key,_ in rows}
        require(not stars.intersection(total|absent),name+' overlap')
        total.update(stars)
        require([len(rows),len(stars)]==report[name],name+' counts')
    require(len(total)==7024,'purged source count')
    return groups


def check_fit(rows,values,intercept,slope):
    require(len(rows)==len(values),'calibration length')
    require(math.isfinite(intercept) and math.isfinite(slope) and slope>0,'rescaling')
    residuals, slopes = [], []
    for (_,label),v in zip(rows,values):
        require(math.isfinite(v) and 0<=v<=1,'calibration probability')
        a = max(1e-12,min(1-1e-12,v))
        diff = rescale(v,intercept,slope)-label
        residuals.append(diff)
        slopes.append(diff*math.log(a/(1-a)))
    # Both scalar derivatives of mean log loss must vanish at an interior optimum.
    worst = max(abs(math.fsum(seq)) for seq in [residuals,slopes])/len(rows)
    require(worst<1e-6,'calibration gradient')
    return worst


def check(folder):
    fit = folder/'fit'
    report = json.loads((fit/'followup.json').read_text())
    groups = partitions(folder/'curves',report)
    keys = None
    means = {}
    for name in ('relu','leaky'):
        with np.load(fit/(name+'.npz'),allow_pickle=False) as d:
            current = d['ids'].tolist()
            truth = [v==2 for v in d['labels'].tolist()]
            unscaled = [sum(row)/3 for row in zip(*d['qp'].tolist())]
            intercept,slope = d['w'].tolist()
            require(list(zip(current,truth))==groups['challenge'],'challenge identities and labels')
            require(d['vp'].shape==(3,len(groups['validation'])),'calibration shape')
            cal = [sum(row)/3 for row in zip(*d['vp'].tolist())]
            gradient = check_fit(groups['validation'],cal,intercept,slope)
            print(name,'largest absolute mean calibration gradient',gradient)
            require(np.isfinite(d['qp']).all() and ((d['qp']>=0)&(d['qp']<=1)).all(),'challenge value')
            require(slope>0 and d['qp'].shape==(3,len(truth)),name+' shape')
        require(len({tuple(row) for row in current})==len(truth),name+' keys')
        if keys is None:
            keys = current,truth
        require(keys==(current,truth),name+' pairing')
        require([len(truth),len({k[0] for k in current})]==report['challenge'],'support')
        for suffix,values in [('',unscaled),('_scaled',[rescale(p,intercept,slope) for p in unscaled])]:
            arm = name+suffix
            ref = report['arms'][arm]
            obs = ref['events']
            grouped = defaultdict(list)
            for row,p,hit in zip(current,values,truth):
                grouped[row[0]].append((p-hit)**2)
            errors = [mean(grouped[k]) for k in sorted(grouped)]
            means[arm] = errors
            require(abs(mean(errors)-ref['star_brier'])<1e-10,arm+' star-level Brier')
            require(sum(p<.5 and hit for p,hit in zip(values,truth))==obs['fn'],arm+' candidate errors')
            require(sum(p>=.5 and not hit for p,hit in zip(values,truth))==obs['fp'],arm+' other errors')
            if not suffix:
                require(Counter(values).most_common(1)[0][1]==ref['tie'],arm+' tie count')
                auc,ap = ranking(list(zip(values,truth)))
                require(abs(auc-obs['auc'])<1e-10 and abs(ap-obs['ap'])<1e-10,arm+' ranks')
            print(arm,'challenge stars',len(errors),'Brier',round(mean(errors),8),
                  'false positive',obs['fp'],'missed',obs['fn'])
    for suffix in ('','_scaled'):
        diff = np.array([v-w for v,w in zip(means['leaky'+suffix],means['relu'+suffix])])
        rng = np.random.default_rng(716)
        result = [float(rng.choice(diff,len(diff)).mean()) for _ in range(5000)]
        paired = [float(mean(diff)),*np.percentile(result,[2.5,97.5]).tolist()]
        require(all(abs(x-y)<1e-10 for x,y in zip(paired,report['change'+suffix])),suffix+' resampling')
    print('Independent intervention metric check passed')


if __name__=='__main__':
    check(Path(sys.argv[1]))
