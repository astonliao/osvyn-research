"""Controlled post hoc comparison. Only the isolated training set is resplit for fitting."""
import hashlib
from pathlib import Path
import numpy as np
import torch
import evaluate as ev
import model
import route


def fold(k):
    digest = hashlib.sha256(('kic-v1/'+str(k)).encode('ascii')).digest()
    return int.from_bytes(digest[:8],'big')%5


def activation_test(cache,out):
    ev.verify(out)
    test = model.Dataset(cache,'test',set())
    with np.load(out/'test.npz',allow_pickle=False) as z:
        p = z['p'].mean(0)
    tied = p==p.max()
    flags = []
    for seed in model.SEEDS:
        net = model.load_net(out/f'model-{seed}.npz')
        records = []
        def collect(layer,args,result):
            records.extend((result==0).all(dim=1).cpu().tolist())
        handle = net.head[1].register_forward_hook(collect)
        # One original and one reversed call per minibatch, in that order.
        dead = []
        for chunk in test.x.split(128):
            records.clear()
            model.predict(net,chunk)
            dead.extend(np.asarray(records).reshape(2,len(chunk)).all(0))
        handle.remove()
        flags.append(dead)
    silent = np.all(flags,axis=0)
    return dict(maximum=float(p.max()),at_maximum=int(tied.sum()),silent=int(silent.sum()),
                both=int(sum(tied&silent)),silent_per_model=np.sum(flags,axis=1).tolist(),
                positions=np.flatnonzero(tied)[:3].tolist())


def logit(p):
    a = np.clip(p,1e-12,1-1e-12)
    return np.log(a/(1-a))


def design(p):
    return np.column_stack([np.ones(len(p)),logit(p)])


def sigmoid(s):
    return 1/(1+np.exp(-np.clip(s,-60,60)))


def platt(p,y):
    x = design(p)
    w = np.array([0.,1.])
    def loss(v):
        q = np.dot(x,v)
        return float(np.logaddexp(0.,q).sum()-np.dot(q,y))
    for _ in range(80):
        s = sigmoid(np.dot(x,w))
        H = np.dot(x.T*(s*(1-s)),x)+1e-9*np.eye(2)
        step = np.linalg.solve(H,np.dot(x.T,s-y))
        scale = 1.
        while scale>1e-10:
            v = w-step*scale
            if v[1]>0 and loss(v)<=loss(w):
                break
            scale *= .5
        if scale<=1e-10:
            break
        w = v
        if max(abs(step))*scale<1e-10:
            break
    return w


def tie(p):
    return int(np.unique(p,return_counts=True)[1].max())


def run(cache,out):
    check = activation_test(cache,out)
    print('mechanism',check,flush=True)
    stars,_ = model.inventory(cache)
    d = model.Dataset(cache,'train',stars['val']|stars['test'])
    groups = np.array([fold(k) for k in d.ids[:,0]])
    train,cal,test = np.flatnonzero(groups>=2),groups==1,groups==0
    keys,labels = d.ids[test],d.types[test]
    y = (labels==2)
    result = dict(activation=check,arms={})
    for k,idx in [('fit',train),('validation',cal),('challenge',test)]:
        result[k] = [len(d.ids[idx]),len(set(d.ids[idx,0]))]
    bins = np.unique(keys[:,0],return_inverse=True)[1]
    errors = {}
    original = model.Net
    class Leaky(original):
        def __init__(self):
            super().__init__()
            self.head[1] = torch.nn.LeakyReLU(.1)
    logs = {}
    for name,arch in [('relu',original),('leaky',Leaky)]:
        vp,qp,logs[name] = [],[],{}
        try:
            model.Net = arch
            for seed in model.SEEDS:
                net,log = model.fit(d,seed,train)
                logs[name][seed] = log
                vp.append(model.predict(net,d.x[cal]))
                qp.append(model.predict(net,d.x[test]))
        finally:
            model.Net = original
        val,raw = np.mean(vp,axis=0),np.mean(qp,axis=0)
        w = platt(val,d.types[cal]==2)
        np.savez(out/(name+'.npz'),vp=vp,qp=qp,ids=keys,labels=labels,w=w)
        for method,pr,pc in [(name,raw,val),(name+'_scaled',sigmoid(np.dot(design(raw),w)),sigmoid(np.dot(design(val),w)))]:
            cuts = route.calibrate(ev.grouped(d.ids[cal],d.types[cal],pc))['policies']
            g = ev.grouped(keys,labels,pr)
            rates = {a:ev.performance(g,c) for a,c in cuts.items()}
            errors[method] = np.bincount(bins,weights=(pr-y)**2)/np.bincount(bins)
            result['arms'][method] = dict(events=ev.classify(labels,pr),tie=tie(pr),
                tie_share=tie(pr)/len(y),star_brier=float(errors[method].mean()),policies=rates,cuts=cuts,
                scale=w.tolist() if method!=name else None)
        result['arms'][name]['seeds'] = [ev.classify(labels,p) for p in qp]
    for s in ('','_scaled'):
        c,t = result['arms']['relu'+s],result['arms']['leaky'+s]
        delta = ev.paired(errors['leaky'+s]-errors['relu'+s])
        result['change'+s] = delta
        result['brier_pass'+s] = bool(delta[0]<=-.005 and delta[2]<0)
    c,t = result['arms']['relu'],result['arms']['leaky']
    result['fix'] = (c['tie_share']>=.05 and t['tie_share']<.01 and result['brier_pass'] and
                     t['events']['auc']>=c['events']['auc']-.01 and t['events']['ap']>=c['events']['ap']-.01 and
                     t['events']['errors']['PC']['rate']<=c['events']['errors']['PC']['rate']+.02)
    result['over_scaled'] = result['fix'] and result['brier_pass_scaled']
    ev.save(out/'followup.json',result)
    ev.save(out/'followup-times.json',logs)
    print('fix',result['fix'],'over scaled',result['over_scaled'])


if __name__=='__main__':
    import sys
    run(*map(Path,sys.argv[1:]))
