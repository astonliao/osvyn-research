"""Calibrate a frozen policy, then evaluate once on untouched stars."""
from pathlib import Path
import hashlib
import json
import math
import time
import numpy as np
import model
from data import LABELS, ROOT
import route

BUDGET = 5000


def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def grouped(ids,tags,p):
    return route.group((str(k),str(i),float(q),int(y==2)) for (k,i),y,q in zip(ids,tags,p))


def checksums(out):
    files = [ROOT/k for k in ['train.py','data.py','model.py','evaluate.py','route.py',
                              'development.py','protocol.md','sources.json','requirements.txt']]
    files += [out/f'model-{i}.npz' for i in model.SEEDS]
    files += [out/'calibration.json',out/'training.json',out/'validation.npz']
    return {f.name:sha(f) for f in files}


def lock(out):
    with np.load(out/'validation.npz',allow_pickle=False) as v:
        g = grouped(v['ids'],v['labels'],v['p'].mean(0))
    detail = route.calibrate(g)
    save(out/'calibration.json',detail)
    save(out/'locked.json',checksums(out))
    print('calibrated',detail['policies'])


def verify(out):
    if checksums(out)!=json.loads((out/'locked.json').read_text()):
        raise ValueError('Frozen implementation, model or calibration changed')


def wilson(k,n):
    if not n:
        return None
    z = 1.95996398454
    a = (k+z*z/2)/(n+z*z)
    half = z*math.sqrt(k*(n-k)/n+z*z/4)/(n+z*z)
    return [max(0.,a-half),min(1.,a+half)]


def summary(groups):
    n = len(groups)
    k = sum(g.wrong for g in groups)
    return dict(n=n,wrong=k,rate=k/n if n else None,interval=wilson(k,n),
                false_promotions=sum(g.fp for g in groups),missed_candidates=sum(g.fn for g in groups))


def performance(g,cuts):
    auto = [z for z in g if route.accept(z,cuts)]
    act = {a:summary([z for z in auto if z.action==a]) for a in route.ACTIONS}
    return dict(coverage=len(auto)/len(g),automatic=summary(auto),actions=act,
                worst_rate=max((v['rate'] for v in act.values() if v['n']),default=None),
                review=summary([z for z in g if not route.accept(z,cuts)]),
                single=summary([z for z in auto if z.size==1]),
                multiple=summary([z for z in auto if z.size>1]))


def classify(tags,p):
    y = (tags==2).astype(int)
    if y.min()==y.max() or not np.isfinite(p).all():
        raise ValueError('Need two classes and finite predictions')
    hit = p>=.5
    order = np.argsort(-p,kind='stable')
    ends = np.r_[np.flatnonzero(np.diff(p[order])),len(y)-1]
    tp = y[order].cumsum()[ends]
    fp = ends+1-tp
    rec = tp/tp[-1]
    ap = float((np.diff(np.r_[0.,rec])*tp/(tp+fp)).sum())
    auc = float((np.diff(np.r_[0.,fp/fp[-1]])*(rec+np.r_[0.,rec[:-1]])*.5).sum())
    by_type = {}
    for j,a in enumerate(LABELS):
        n = int(sum(tags==j))
        errors = int(((hit!=y)&(tags==j)).sum())
        by_type[a] = dict(n=n,errors=errors,rate=errors/n if n else None)
    return dict(accuracy=float(np.mean(hit==y)),brier=float(np.mean((p-y)**2)),
                auc=auc,ap=ap,errors=by_type,
                tn=int(sum(~hit&(y==0))),fp=int(sum(hit&(y==0))),
                fn=int(sum(~hit&(y==1))),tp=int(sum(hit&(y==1))))


def paired(d):
    """Bootstrap means, preserving the whole star. Small batches limit peak memory."""
    rng = np.random.default_rng(716)
    means = []
    for i in range(0,BUDGET,50):
        batch = rng.integers(len(d),size=(min(50,BUDGET-i),len(d)))
        means.append(d[batch].mean(axis=1))
    return [float(np.mean(d)),*np.quantile(np.concatenate(means),[.025,.975]).tolist()]


def compare(g,cuts):
    metrics = {k:performance(g,t) for k,t in cuts.items()}
    keep = {k:np.array([route.accept(x,t) for x in g],dtype=int) for k,t in cuts.items()}
    for k,s in metrics.items():
        s['holm_minus_this_coverage'] = paired(keep['holm']-keep[k])
        for a in route.ACTIONS:
            s['actions'][a]['eligible'] = sum(t.action==a for t in g)
    return metrics


def judge(metrics,classifier):
    ok = bool(classifier['auc']>=.90 and classifier['ap']>=.75)
    support = all(v['n'] and v['rate']<=.05 for v in metrics['holm']['actions'].values())
    def gain(control):
        d,lo,_ = metrics[control]['holm_minus_this_coverage']
        return bool(ok and support and d>=.05 and lo>0)
    return dict(classifier=ok,both_actions=bool(support),primary=gain('shared'),
                bonferroni=gain('bonferroni'))


def final(cache,out):
    verify(out)
    stars,_ = model.inventory(cache)
    train = model.Dataset(cache,'train',stars['val']|stars['test'])
    val = model.Dataset(cache,'val',stars['test'])
    test = model.Dataset(cache,'test',set())
    for a,b in [(train,val),(train,test),(val,test)]:
        model.independent(a,b)
    nets = [model.load_net(out/f'model-{seed}.npz') for seed in model.SEEDS]
    start = time.perf_counter()
    p = np.stack([model.predict(net,test.x) for net in nets])
    elapsed = time.perf_counter()-start
    print('test inference seconds',elapsed,flush=True)
    np.savez(out/'test.npz',ids=test.ids,labels=test.types,p=p)
    scores = p.mean(0)
    groups = grouped(test.ids,test.types,scores)
    cuts = json.loads((out/'calibration.json').read_text())['policies']
    metrics = compare(groups,cuts)
    event = {str(k):classify(test.types,q) for k,q in zip(model.SEEDS,p)}
    event['ensemble'] = classify(test.types,scores)
    # Deliberately basic shape check, not a competitive classifier.
    center = test.x.numpy()[:,496:507].mean(1)
    event['center'] = classify(test.types,1/(1+np.exp(5*(center+.5))))
    failures = []
    for kind in range(3):
        idx = np.flatnonzero((test.types==kind)&((scores>=.5)!=(kind==2)))
        for i in sorted(idx,key=lambda j:-abs(scores[j]-.5))[:3]:
            g = next(g for g in groups if g.key==str(test.ids[i,0]))
            failures.append(dict(row=int(i),truth=LABELS[kind],p=float(scores[i]),
                                 action=g.action,events=g.size,auto=route.accept(g,cuts['holm'])))
    res = dict(test=test.summary(),events=event,all_stars=summary(groups),policies=metrics,
               gates=judge(metrics,event['ensemble']),failure_rows=failures)
    save(out/'results.json',res)
    print(res['test'],res['gates'],flush=True)


if __name__=='__main__':
    import sys
    if sys.argv[1]=='lock':
        lock(Path(sys.argv[2]))
    elif sys.argv[1]=='test':
        final(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        raise SystemExit('Use lock OUT or test CACHE OUT')
