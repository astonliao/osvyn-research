"""A paired source-use experiment, with evaluation truth kept out of the ranking functions."""

import numpy as np
from source import check, sha
from proof import ratio,solve,verify

METHODS = ('absolute','file','five','group')


def moments(x):
    blocks = x.reshape(-1,6,4,9,4,3).transpose(0,1,3,5,2,4).reshape(len(x),162,16)
    mu = blocks.mean(2)
    centered = blocks - mu[:,:,None]
    return mu, (centered**2).mean(2),centered


def distances(probes,bank,mode):
    check(mode in ('structure','rgb'))
    y = bank.astype(np.float64)
    rows = []
    if mode=='structure':
        v,b,z = moments(y)
    else:
        flat = y.reshape(len(bank),-1)
        energy = np.square(flat).sum(1)
    for start in range(0,len(probes),16):
        x = probes[start:start+16].astype(np.float64)
        if mode=='structure':
            u,a,w = moments(x)
            p = (2*u[:,None]*v+2.55**2)/(u[:,None]**2+v**2+2.55**2)
            cov = np.einsum('ikl,jkl->ijk',w,z)/16
            q = (2*cov+7.65**2)/(a[:,None]+b+7.65**2)
            d2 = (1-p*q).mean(2)
        else:
            f = x.reshape(len(x),-1)
            d2 = ((f*f).sum(1)[:,None]+energy-2*np.einsum('ij,kj->ik',f,flat))/flat.shape[1]
        check(np.isfinite(d2).all() and d2.min()>=-1e-10)
        rows.append(np.sqrt(d2.clip(min=0)))
    return np.concatenate(rows)


def rank(ids,d,records):
    check(len(ids)==len(d)>=6 and len(set(ids))==len(ids))
    check(all(0<=v<=w for v,w in zip(d,d[1:])))
    same = records[ids[0]]==records[ids[1]]
    check(not same or records[ids[0]]!=records[ids[2]])
    return [d[0],ratio(d[0],d[1]),ratio(d[0],sum(d[1:6])/5),ratio(d[0],d[1+int(same)])]


def eligible(rows,split,phase,extra):
    return [i for i,row in enumerate(rows) if (extra or row[1]=='001') and
            (phase=='test' or split[i]!='test')]


def truth(rows,split,phase):
    check(phase in ('dev','test'))
    alt = {r[0] for i,r in enumerate(rows) if split[i]==phase and r[1]=='Mask'}
    return [i for i,r in enumerate(rows) if r[1]=='001' and r[0] in alt]


def token(r):
    return ('A' if r[1]=='001' else 'B')+sha(r[5].encode())[:16]


def relationships(rows,idx):
    primary = {rows[i][0]:token(rows[i]) for i in idx if rows[i][1]=='001'}
    return sorted((primary[rows[i][0]],token(rows[i])) for i in idx if rows[i][1]=='Mask')


def trial(matrix,rows,idx,sources):
    """Log the nearest six for each authorized context. Tie stream is independent of distance."""
    look = {i:token(rows[i]) for i in idx}
    check(len(set(look.values()))==len(look))
    records = [r[0] for r in rows]
    requests,attempts,values = [],[],[]
    coin = np.random.default_rng(1532).integers(2,size=len(matrix))
    check(len(matrix)==len(sources)*24)
    for i,dist in enumerate(matrix):
        origin = records[sources[i%len(sources)]]
        order = sorted(idx,key=dist.__getitem__)
        for present in (True,False):
            top = order[:6] if present else [j for j in order if records[j]!=origin][:6]
            d = list(map(float,dist[top]))
            tie = sha(f'{i}-{int(coin[i])^int(present)}'.encode())
            requests.append(dict(files=[look[j] for j in top[:3]],d=d[:3],tie=tie))
            values.append(rank(top,d,records))
            attempts.append(dict(ids=top,d=d,origin=origin,hit=origin==records[top[0]],
                                 sibling=records[top[0]]==records[top[1]],present=present))
    return requests,attempts,np.array(values)


def ordering(scores,keys):
    return np.lexsort((np.array(keys),scores))


def selected(order,count):
    mask = np.zeros(len(order),dtype=bool)
    mask[order[:count]] = True
    return mask


def bootstrap(groups,arms,repetitions=5000):
    """Replicated rows are contiguous at their tie key. Permit a partial last multiplicity."""
    rng = np.random.default_rng(935)
    names,group = np.unique(groups,return_inverse=True)
    estimates = {name:[] for name in arms}
    for start in range(0,repetitions,125):
        reps = rng.multinomial(len(names), np.full(len(names),1/len(names)),
                               size=min(125,repetitions-start))
        weights = reps[:,group].astype(np.int32)
        k = weights.sum(axis=1)//2
        check(k.min()>0)
        for name,(order,hit) in arms.items():
            w = weights[:,order]
            after = w.cumsum(axis=1,dtype=np.int32)
            # count retained copies at each rank
            use = w - np.minimum(w,(after-k[:,None]).clip(min=0))
            estimates[name].append(100*use[:,hit[order]].sum(1)/k)
    return {k:np.concatenate(v) for k,v in estimates.items()}


def summarize(keys,attempts,values,subgroups,replications):
    n = len(attempts)//2
    hit = np.array([a['hit'] for a in attempts])
    present = np.array([a['present'] for a in attempts])
    orders,counts,keep = {},{},{}
    for j,name in enumerate(METHODS):
        order = ordering(values[:,j],keys)
        yes = selected(order,n)
        orders[name] = order,hit
        keep[name] = yes
        by = {}
        for g,labels in subgroups.items():
            by[g] = {str(k):[int((yes & hit & (labels==k)).sum()),int((yes & (labels==k)).sum()),
                             int((present & (labels==k)).sum())] for k in np.unique(labels)}
        counts[name] = dict(correct=int((yes & hit).sum()),absent=int((yes & ~present).sum()),
                            wrong=int((yes & present & ~hit).sum()),by=by)
        check(sum(counts[name][k] for k in ('correct','absent','wrong'))==n)
    replications.update(orders)
    return dict(review=n,ceiling=int(hit.sum()),methods=counts),keep


def compare(arms,groups):
    draws = bootstrap(groups,arms)
    def value(k):
        order,hit = arms[k]
        return float(hit[order[:len(hit)//2]].mean()*100)
    pairs = [('all_'+m,'base_'+m) for m in METHODS]
    pairs += [('all_group','all_'+m) for m in METHODS[:-1]]
    return {u+'-'+v:[value(u)-value(v),*np.percentile(draws[u]-draws[v],[2.5,97.5]).tolist()]
            for u,v in pairs}


def decisions(changes,report):
    d = changes['all_file-base_file']
    first = d[0]<=-5 and d[2]<0 and changes['all_group-base_group'][0]>=-2
    grouped = report['methods']['group']['by']
    reg = {}
    for m in METHODS[:-1]:
        def gap(label):
            return {k:100*(a-report['methods'][m]['by'][label][k][0])/n
                    for k,(a,_,n) in grouped[label].items()}
        gain,low,_ = changes['all_group-all_'+m]
        # Per-stratum net gain per 100 available positive requests. Workload is pooled.
        reg[m] = dict(by_seed=gap('seed'),by_strength=gap('strength'),
                      worst_name=min(gap('scientific').items(),key=lambda z:(z[1],z[0])))
        reg[m]['pass'] = (gain>=5 and low>0 and min(reg[m]['by_seed'].values())>0
                          and min(reg[m]['by_strength'].values())>=-2)
    return dict(dilution=first,recommend=all(r['pass'] for r in reg.values()),detail=reg)


def certify(requests,links,keep):
    budget = int(keep.sum())
    proof,summary = solve(requests,links,budget)
    verify(requests,budget,proof)
    check(set(proof['selected'])=={q['tie'] for q,y in zip(requests,keep) if y})
    summary['pass'] = bool(2*summary['disclosed']<summary['distinct_pairs'])
    return proof,summary
