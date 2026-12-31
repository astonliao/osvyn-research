"""Compare segmentation and queue decisions without using a clinical label."""
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
import numpy as np
import measure

CUTS = tuple(product((.35,.50,.65),repeat=2))
SIGNALS = ('uncertainty','disagreement','spread')


def largest(mask):
    """Largest four-connected region, merging horizontal runs that overlap on adjacent rows."""
    starts = np.diff(np.pad(mask.astype('int8'),((0,0),(1,1))),axis=1)
    rows,left = np.nonzero(starts==1)
    _,right = np.nonzero(starts==-1)
    if not len(left):
        return np.zeros_like(mask)
    parent = list(range(len(rows)))
    def find(i):
        while parent[i]!=i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    first = 0
    for i,row in enumerate(rows):
        while rows[first]<row-1 or (rows[first]==row-1 and right[first]<=left[i]):
            first += 1
        j = first
        while j<i and rows[j]==row-1 and left[j]<right[i]:
            a,b = find(i),find(j)
            if a!=b:
                parent[max(a,b)] = min(a,b)
            j += 1
    roots = np.array([find(i) for i in range(len(rows))])
    chosen = np.bincount(roots,weights=right-left).argmax()
    out = np.zeros_like(mask)
    for i in np.flatnonzero(roots==chosen):
        out[rows[i],left[i]:right[i]] = True
    return out


def hard(p,cut,constrain=True):
    a,b = p[0]>=cut[0],p[1]>=cut[1]
    if constrain:
        a = largest(a)
        b = largest(b & a)
    return np.stack([a,b])


def uncertain(p,hard_masks):
    scores = []
    for ch,m in zip(p,hard_masks):
        edge = measure.rim(m,2)
        if not edge.any():
            return 1.
        u = ch[edge]
        scores.append(float(np.mean(4*u*(1-u))))
    return float(np.mean(scores))


def infer(probs,threshold):
    p = (probs[0]+probs[1])*.5
    m = hard(p,threshold)
    a,b = [hard(arr,threshold) for arr in probs]
    ratios = [measure.ratio(hard(p,c)) for c in CUTS]
    signals = dict(uncertainty=uncertain(p,m),
                   disagreement=1-np.mean([measure.dice(x,y) for x,y in zip(a,b)]),
                   spread=max(ratios)-min(ratios) if None not in ratios else 1.)
    if measure.ratio(m) is None:
        signals = {k:1. for k in SIGNALS}
    return dict(constrained=m,plain=hard(p,threshold,False),seed41=a,seed79=b),signals


def metrics(pred,refs):
    e = measure.ratio(pred)
    ratios = [measure.ratio(r) for r in refs]
    return dict(dice=[[measure.dice(a,b) for a,b in zip(pred,r)] for r in refs],
                ratio_error=[measure.delta(e,d) for d in ratios],
                empty=[not bool(v.any()) for v in pred],
                empty_references=sum(v is None for v in ratios))


def ranks(a):
    indices = np.argsort(a,kind='stable')
    sorted_a = a[indices]
    lo = np.searchsorted(sorted_a,a,side='left')
    hi = np.searchsorted(sorted_a,a,side='right')
    return (lo+hi)/(2*len(a))


def priorities(x):
    per_person = np.max(x.reshape(-1,2,3),axis=1)
    scores = {k:per_person[:,i] for i,k in enumerate(SIGNALS)}
    scores['combined'] = np.mean([ranks(v) for v in scores.values()],axis=0)
    return scores


def ordering(score,tie):
    return np.lexsort((tie,-score))


def queues(x,counts,tie):
    n = len(counts)
    k = n//4
    result = {}
    for name,score in priorities(x).items():
        ranked = ordering(score,tie)
        result[name] = int(counts[ranked[:k]].sum())
    result['uniform'] = int(counts.sum())*k/n
    return result


def assess(root,arm,models,average,threshold=None):
    if arm not in ('development','test') or (arm=='test' and threshold is None):
        raise ValueError('Freeze all choices on development')
    import segment
    keys = measure.ids(root,arm)
    def batches():
        for i in range(0,len(keys),4):
            chunk = keys[i:i+4]
            x = np.stack([segment.original(root,k) for k in chunk])
            preds = [segment.predict(m,x) for m in models]
            for k,a,b in zip(chunk,*preds):
                yield a,b,measure.references(root,k)
    fit_curves = {}
    if threshold is None:
        records = {c:[] for c in CUTS}
        for a,b,refs in batches():
            p = (a+b)*.5
            for c in CUTS:
                records[c].append(float(np.mean(metrics(hard(p,c),refs)['dice'])))
        fit_curves = {str(c):float(np.mean(v)) for c,v in records.items()}
        threshold = min(CUTS,key=lambda c:(-fit_curves[str(c)],sum(abs(v-.5) for v in c),c))
    estimates = defaultdict(list)
    inputs = []
    for a,b,refs in batches():
        arms,signals = infer((a,b),threshold)
        arms['constant'] = average>=.5
        for name,m in arms.items():
            estimates[name].append(metrics(m,refs))
        inputs.append([signals[k] for k in SIGNALS])
    return list(threshold),fit_curves,estimates,np.asarray(inputs)


def arrays(rows):
    n = len(rows)//2
    # Dimensions are participant, eye, grader and (for Dice) structure.
    overlap = np.asarray([r['dice'] for r in rows]).reshape(n,2,2,2)
    error = np.asarray([r['ratio_error'] for r in rows]).reshape(n,2,2)
    return overlap,error


def label_counts(estimated):
    error = arrays(estimated['constrained'])[1]
    return (error.mean(2)>=.10).sum(1)


def select(estimated,x):
    counts = label_counts(estimated)
    cases = queues(x,counts,np.random.default_rng(827).permutation(len(counts)))
    return min([*SIGNALS,'uniform'],key=lambda s:(-cases[s],s))


def summarize(estimated,x,baseline):
    counts = label_counts(estimated)
    n = len(counts)
    budget = n//4
    rng = np.random.default_rng(827)
    tie = rng.permutation(n)
    sampled = rng.integers(n,size=(2000,n))
    def paired(score):
        low,high = np.quantile(score[sampled].mean(1),[.025,.975])
        return [float(score.mean()),float(low),float(high)]
    def cells(data):
        return {side+'_'+expert+'_'+structure:paired(data[:,i,j,k])
                for i,side in enumerate(['right','left'])
                for j,expert in enumerate(['grader1','grader2'])
                for k,structure in enumerate(['disc','cup'])}
    performance = {}
    target,errors = arrays(estimated['constrained'])
    for key,rows in estimated.items():
        overlap,error = arrays(rows)
        groups = cells(overlap)
        performance[key] = dict(mean_dice=paired(overlap.mean((1,2,3))),
            mean_ratio_error=paired(error.mean((1,2))),
            by_grader_and_structure=overlap.mean((0,1)).tolist(),
            ratio_by_grader=error.mean((0,1)).tolist(),
            dice_by_eye_grader_structure=groups,worst=min(groups,key=lambda k:groups[k][0]),
            empty_per_structure=np.sum([r['empty'] for r in rows],axis=0).tolist(),
            empty_reference_pairs=sum(r['empty_references'] for r in rows),
            paired_dice_gain=paired((target-overlap).mean((1,2,3))),
            paired_ratio_error_change=paired((errors-error).mean((1,2))),
            paired_disc_gain=paired((target-overlap)[:,:,:,0].mean((1,2))),
            paired_cup_gain=paired((target-overlap)[:,:,:,1].mean((1,2))))
    selected = queues(x,counts,tie)
    draws = defaultdict(list)
    for ids in sampled:
        total = int(counts[ids].sum())
        if not total:
            continue
        boot = queues(x.reshape(n,2,3)[ids].reshape(-1,3),counts[ids],tie[ids])
        for k,v in boot.items():
            draws[k].append((boot['combined']-v)/total)
    total = int(counts.sum())
    table = {}
    for k,v in selected.items():
        advantage = (selected['combined']-v)/total if total else None
        interval = np.quantile(draws[k],[.025,.975]).tolist() if draws[k] else [None,None]
        table[k] = dict(caught=v,missed=total-v,unflagged_reviewed=2*budget-v,
                        fraction=v/total if total else None,combined_gain=[advantage,*interval])
    diff,lo,hi = table[baseline]['combined_gain']
    flags = errors.mean(2)
    order = ordering(priorities(x)['combined'],tie)
    missed = flags[order[budget:]]
    person,side = np.unravel_index(missed.argmax(),missed.shape)
    index = order[budget+person]
    failure = dict(worst_unreviewed_error=float(flags[index,side]),
                   corresponding_mean_dice=target[index,side].mean(0).tolist(),
                   flagged_eyes_on_high_disc_overlap=int(((flags>=.10)&(target[:,:,:,0].mean(2)>=.90)).sum()))
    quality = target.mean((0,1))
    gates = dict(floor=bool((quality[:,0]>=.80).all() and (quality[:,1]>=.60).all()),
                 beats_constant=performance['constant']['paired_dice_gain'][0]>=.10,
                 structure=min(performance['plain']['paired_'+k+'_gain'][0] for k in ('disc','cup'))>=-.02,
                 queue=diff is not None and lo is not None and diff>=.10 and lo>0)
    return dict(people=n,eyes=2*n,performance=performance,flagged=total,budget_people=budget,
                baseline=baseline,queue=table,zero_flag_draws=2000-len(draws['combined']),
                failure=failure,gates=gates)
