"""Evaluate attainable sensitivity under a hard false-positive budget, preserving score ties."""
from dataclasses import dataclass
import numpy as np
from intake import check
from matching import cap_mask,classify,score_groups

RATES = np.array([.125,.25,.5,1.,2.,4.,8.])


@dataclass
class Evidence:
    person: str
    subset: int
    diameter: np.ndarray
    best: np.ndarray
    false: np.ndarray
    kept: int
    available: int


def score(data,predictions,rounding=None,mode='strict',diameter=10.):
    check(mode in ('strict','before','none'))
    check(len(predictions)==sum(len(row) for _,_,row,_,_ in data))
    result = []
    j = 0
    for person,sub,row,refs,_ in data:
        raw = predictions[j:j+len(row)]
        j += len(row)
        check(np.isfinite(raw).all())
        p = raw if rounding is None else np.around(raw,rounding)
        keep = np.ones(len(p),bool) if mode=='none' else cap_mask(raw if mode=='before' else p)
        mask,fp = classify(row[:,:3],refs,diameter)
        best,errors = score_groups(p,mask,fp,keep)
        result.append(Evidence(person,sub,refs[0][:,3],best,errors,int(keep.sum()),len(keep)))
    return result


def operating(samples):
    """Smallest excluded false score gives a strict lower threshold, including all valid ties."""
    check(samples)
    hits = np.concatenate([s.best for s in samples])
    errors = np.sort(np.concatenate([s.false for s in samples]))[::-1]
    limits = np.floor(RATES*len(samples)).astype(int)
    threshold = np.array([errors[k] if k<len(errors) else -np.inf for k in limits])
    false = (errors[:,None]>threshold).sum(axis=0)
    true = (hits[:,None]>threshold).sum(axis=0)
    check(len(hits)>0 and (false<=limits).all())
    return true/len(hits),true,false,threshold


def curves(samples):
    """Independent pooled threshold sweep including single-score groups and missed references."""
    n = sum(len(s.best) for s in samples)
    truth = np.concatenate([s.best[np.isfinite(s.best)] for s in samples])
    fp = np.concatenate([s.false for s in samples])
    all_scores = np.concatenate([truth,fp])
    values,ids = np.unique(-all_scores,return_inverse=True)
    y = np.r_[0,np.cumsum(np.bincount(ids[:len(truth)],minlength=len(values)))]
    x = np.r_[0,np.cumsum(np.bincount(ids[len(truth):],minlength=len(values)))]
    select = np.r_[x[1:]!=x[:-1],True]
    xv,yv = x[select],y[select]
    check(n>0)
    attained = yv[np.searchsorted(xv,RATES*len(samples),side='right')-1]/n
    return attained,np.interp(RATES*len(samples),xv,yv)/n


def report(samples,detail=True):
    values,tp,fp,cut = operating(samples)
    compare,interpolated = curves(samples)
    check(np.array_equal(compare,values),'threshold disagreement')
    info = dict(scans=len(samples),patients=len({s.person for s in samples}),
                references=sum(len(s.best) for s in samples),marks=sum(s.kept for s in samples),
                unfilled_after_cap=sum(max(0,min(s.available,100)-s.kept) for s in samples),
                sensitivities=values.tolist(),average=float(values.mean()),hit=tp.tolist(),
                actual_false=fp.tolist(),linear=interpolated.tolist())
    if detail:
        info['groups'] = groups(samples,cut[3])
    return info


def groups(samples,cut):
    out = {}
    for name in ('under6','middle','10plus','subset2','subset3','other'):
        n,h,fp = 0,0,0
        for s in samples:
            if name.startswith('subset') and name!='subset'+str(s.subset):
                continue
            if name=='other' and s.subset in (2,3):
                continue
            d = s.diameter
            f = {'under6':d<6,'middle':(d>=6)&(d<10),'10plus':d>=10}.get(name,np.ones(len(d),bool))
            n += int(f.sum())
            h += int(((s.best>cut)&f).sum())
            fp += int((s.false>cut).sum())
        if n:
            out[name] = dict(hits=h,n=n,sensitivity=h/n)
            if name.startswith('subset'):
                out[name]['false_marks'] = fp
    return out


def simulate(samples,weights,patients):
    """Re-fit the empirical operating point in each whole-patient draw."""
    index = {k:j for j,k in enumerate(patients)}
    unit = [index[s.person] for s in samples]
    study = np.bincount(unit,minlength=len(index))
    refs = np.bincount(unit,weights=[len(s.best) for s in samples],minlength=len(index)).astype('int64')
    def sorted_ids(field):
        arrays = [getattr(s,field) for s in samples]
        vals = np.concatenate(arrays)
        ids = np.repeat(unit,[len(x) for x in arrays])
        sort = np.argsort(-vals)
        return -vals[sort],ids[sort]
    miss,negative = sorted_ids('false')
    pos,positive = sorted_ids('best')
    miss = np.r_[miss,np.inf]
    # All observations of an absent patient receive weight zero.
    out = np.empty((len(weights),8))
    for i,w in enumerate(weights):
        n = int(w@refs)
        check(n>0)
        budgets = np.floor(RATES*int(w@study)).astype('int64')
        cumulative = np.cumsum(w[negative],dtype='int32')
        critical = miss[np.searchsorted(cumulative,budgets,side='right')]
        keep = np.searchsorted(pos,critical,side='left')
        hit = np.r_[0,np.cumsum(w[positive],dtype='int32')]
        out[i,:7] = hit[keep]/n
    out[:,7] = out[:,:7].mean(axis=1)
    return out


def bootstrap(arms,repeats=5000):
    first = next(iter(arms.values()))
    ids = [s.person for s in first]
    patients = sorted(set(ids))
    check(all([s.person for s in a]==ids for a in arms.values()))
    count = len(patients)
    rng = np.random.default_rng(873)
    weights = np.asarray([np.bincount(rng.integers(count,size=count),minlength=count)
                          for _ in range(repeats)],dtype='int32')
    return {name:simulate(value,weights,patients) for name,value in arms.items()}


def bounds(rows):
    return np.percentile(rows,[2.5,97.5],axis=0).T.tolist()


def contrast(a,b):
    p,q = operating(a),operating(b)
    check(len(a)==len(b))
    err,win,loss = [],0,0
    for x,y in zip(a,b):
        check(x.person==y.person and np.array_equal(x.diameter,y.diameter))
        yes,no = x.best>p[3][3],y.best>q[3][3]
        win += int((yes&~no).sum())
        loss += int((~yes&no).sum())
        err.append(int((x.false>p[3][3]).sum())-int((y.false>q[3][3]).sum()))
    check(win-loss==int(p[1][3]-q[1][3]))
    return dict(change=(p[0]-q[0]).tolist(),gained=win,lost=loss,
                more_false=sum(e>0 for e in err),fewer_false=sum(e<0 for e in err),
                worst_false_change=max(err),best_false_change=min(err))
