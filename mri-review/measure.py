"""Equal case weights, including empty cases. All returned results are aggregates."""
import hashlib
import numpy as np

from certificate import (ORDERS, alternatives, integer_scale, ordering, paired_counts, solve, steps)
from reader import require

REGIONS = ("whole","core","enhancing","code1","code2")
GROUPS = ((1,2,3),(2,3),(3,),(1,),(2,))


def summary(pred, ref, cuts):
    tables = np.stack([np.bincount((p*4+y).ravel(),minlength=16).reshape(4,4)
                       for p,y in zip(pred,ref)])
    scores, regions = [], {}
    for region,group in zip(REGIONS,GROUPS):
        pc = tables[:,group,:].sum(axis=(1,2))
        rc = tables[:,:,group].sum(axis=(1,2))
        tp = tables[:,group,:][:,:,group].sum(axis=(1,2))
        den = pc+rc
        d = np.divide(2*tp,den,out=np.ones(len(pc)),where=den>0)
        scores.append(d)
        regions[region] = dict(dice=float(d.mean()), pooled=float(2*tp.sum()/den.sum()) if den.sum() else 1.,
                               present=float(d[rc>0].mean()) if np.any(rc) else None,
                               empty=int(sum(rc==0)), false_calls=int(sum((rc==0)&(pc>0))),
                               missed=int(sum((rc>0)&(pc==0))), reference_voxels=int(rc.sum()),
                               predicted_voxels=int(pc.sum()), overlap=int(tp.sum()))
    volumes = tables[:,:,1:].sum(axis=(1,2))
    if cuts is None:
        cuts = np.quantile(volumes,[.25,.5,.75]).tolist()
    idx = np.searchsorted(cuts,volumes,side="left")
    matrix = np.stack(scores[:3],axis=1)
    sub = []
    for i in range(4):
        require(np.any(idx==i), "missing volume stratum")
        sub.append(dict(n=int(sum(idx==i)),mean=float(matrix[idx==i].mean()),
                        regions=matrix[idx==i].mean(axis=0).tolist()))
    aggregate = dict(mean=float(matrix.mean()), cases=len(ref),
                     worst_group=min(g["mean"] for g in sub),
                     worst_region=float(matrix.mean(axis=0).min()),
                     worst_group_region=min(min(g["regions"]) for g in sub),
                     regions=regions, groups=sub, cuts=cuts)
    return aggregate, matrix


def ci(data):
    return np.quantile(data,[.025,.975],axis=0).tolist()


def comparisons(preds,y,cuts=None):
    models, matrices = {}, {}
    for name,p in sorted(preds.items()):
        models[name],matrices[name] = summary(p,y,cuts)
    delta = matrices["nested"]-matrices["flat"]
    d = delta.mean(axis=1)
    groups = [t["mean"]-c["mean"] for t,c in zip(models["nested"]["groups"],models["flat"]["groups"])]
    seeds = [models[f"nested-{s}"]["mean"]-models[f"flat-{s}"]["mean"] for s in (17,53)]
    boot = np.random.default_rng(413).integers(len(y),size=(5000,len(y)))
    interval = ci(d[boot].mean(axis=1))
    checks = dict(effect=bool(d.mean()>=.02),positive_interval=interval[0]>0,
                  positive_seeds=min(seeds)>0,stable_regions=bool(delta.mean(axis=0).min()>=-.02),
                  stable_groups=min(groups)>=-.02)
    i = int(np.argmin(d))
    worst = dict(change=float(d[i]),flat=matrices["flat"][i].tolist(),
                 nested=matrices["nested"][i].tolist(),
                 counts=np.bincount(y[i].ravel(),minlength=4).tolist())
    diff = dict(mean=float(d.mean()),interval=interval,by_region=delta.mean(axis=0).tolist(),
                region_interval=ci(delta[boot].mean(axis=1)), by_seed=seeds,by_volume=groups,
                losses=int(sum(d<0)),wins=int(sum(d>0)),loss_rate_interval=ci((d[boot]<0).mean(axis=1)),
                worst=worst,checks=checks,adopt=all(checks.values()))
    return dict(models=models,change=diff)


def disagreement(a,b):
    return [int(np.count_nonzero(x!=y))/max(1,int(np.count_nonzero(x|y))) for x,y in zip(a,b)]


def costs(raw, conflicts):
    lead = sum(r[0] for r in raw)
    if not lead:
        return None
    sign = 1 if lead>0 else -1
    base = sum(min(sign*v for v in r) for r in raw)
    gains = [sign*r[0]-min(sign*v for v in r) for r in raw]
    width = [max(r)-min(r) for r in raw]
    return [steps(base,gains,ordering(v)) for v in (gains,conflicts,width)]


def budget(rows, conflicts, report):
    _,raw = integer_scale(rows)
    n = len(raw)
    values = costs(raw,conflicts)
    if values is None:
        return dict(tied=True)
    opt, dis, wide = values
    require(opt == report["minimum_to_certify"] and opt <= min(dis,wide), "invalid certificate")
    sign = 1 if report["lead"]=="B" else -1
    base = sum(min(sign*v for v in r) for r in raw)
    gains = [sign*r[0]-min(sign*v for v in r) for r in raw]
    gen = np.random.default_rng(428)
    random = [steps(base,gains,gen.permutation(n)) for _ in range(1000)]
    bootstrap = np.random.default_rng(413).integers(n,size=(5000,n))
    draws = [costs([raw[i] for i in pick],[conflicts[i] for i in pick]) for pick in bootstrap]
    valid = np.asarray([d for d in draws if d is not None],float)
    require(len(valid)>0, "all resampled comparisons tied")
    saving = (valid[:,1:].min(axis=1)-valid[:,0])/n
    return dict(full=n,optimal=opt,disagreement=dis,width=wide,random_mean=float(np.mean(random)),
                random_range=ci(random),boot_count=len(valid),boot_cost_fraction=ci(valid/n),
                boot_paired_saving_fraction=ci(saving),saved_vs_best=min(dis,wide)-opt,
                passed=bool(10*opt<=9*min(dis,wide) and 4*opt<=3*n and min(dis,wide)>0))


def stress(a,b,y,cuts):
    tables = paired_counts(a,b,y)
    def comparison(swap):
        rows = alternatives(tables,swap)
        result = solve(rows)
        details = {k:v for k,v in result.items() if k not in ("verify","erase")}
        means = [float(sum(col)/len(rows)) for col in zip(*rows)]
        details["global_gaps"] = means
        details["one_global_key"] = int(min(means)<=0<=max(means))
        details["global_reversal"] = min(means)<0<max(means)
        if not swap:
            details["costs"] = budget(rows,disagreement(a,b),result)
        return details
    changed = np.array([0,1,3,2],dtype="u1")[y]
    moves = []
    for p in (a,b):
        orig = summary(p,y,cuts)[1]
        faulty = summary(p,changed,cuts)[1]
        require(np.array_equal(orig[:,:2],faulty[:,:2]),"unexpected change to whole or core")
        d = faulty[:,2]-orig[:,2]
        pick = np.random.default_rng(413).integers(len(d),size=(5000,len(d)))
        moves.append(dict(original=float(orig[:,2].mean()),swapped=float(faulty[:,2].mean()),
                          difference=float(d.mean()),interval=ci(d[pick].mean(axis=1)),
                          unchanged_whole_core=len(d), changed_enhancing=int(np.count_nonzero(d))))
    return dict(any_permutation=comparison(False),only_23=comparison(True),swap_effect=moves,
                swap_gate=max(abs(z["difference"]) for z in moves)>=.1,
                vocabulary=[list(o) for o in ORDERS])


def assess(preds, y, cuts):
    result = comparisons(preds,y,cuts)
    result["stress"] = stress(preds["flat"],preds["nested"],y,result["models"]["flat"]["cuts"])
    result["digests"] = {k:hashlib.sha256(arr.tobytes()).hexdigest() for k,arr in
                         sorted({**preds,"reference":y}.items())}
    return result
