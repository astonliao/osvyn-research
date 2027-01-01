"""Resample entire putative image families. Keep the original case-only analysis for sensitivity."""
import numpy as np
from reader import require


def resamples(groups):
    keys = sorted(set(groups))
    blocks = [np.flatnonzero(np.array(groups)==k) for k in keys]
    selections = np.random.default_rng(413).integers(len(blocks),size=(5000,len(blocks)))
    return blocks,selections


def family_interval(values,groups):
    blocks,picks = resamples(groups)
    require(len(values)==len(groups),"mismatched sizes")
    row = np.asarray(values)
    matrix = row.reshape(len(groups),-1)
    totals = np.stack([matrix[i].sum(axis=0) for i in blocks])
    sizes = np.array([len(i) for i in blocks])
    boot = totals[picks].sum(axis=1)/sizes[picks].sum(axis=1,keepdims=True)
    weighted = totals/sizes[:,None]
    return dict(families=len(blocks),largest=int(sizes.max()),mean=matrix.mean(axis=0).tolist(),
                interval=np.quantile(boot,[.025,.975],axis=0).tolist(),equal=weighted.mean(axis=0).tolist(),
                equal_interval=np.quantile(weighted[picks].mean(axis=1),[.025,.975],axis=0).tolist())


def group_review(a,b,y,groups):
    from certificate import paired_counts,alternatives,integer_scale
    from measure import disagreement,costs
    _,raw = integer_scale(alternatives(paired_counts(a,b,y)))
    conflicts = disagreement(a,b)
    blocks,picks = resamples(groups)
    vals = []
    for selection in picks:
        pick = np.concatenate([blocks[j] for j in selection])
        result = costs([raw[i] for i in pick],[conflicts[i] for i in pick])
        if result:
            x,u,v = result
            vals.append(np.array([x,u,v,min(u,v)-x])/len(pick))
    return dict(n=len(vals),fraction_intervals=np.quantile(vals,[.025,.975],axis=0).tolist() if vals else None)


def grouped(report,preds,y,groups):
    from measure import summary
    cuts = report["models"]["flat"]["cuts"]
    left,right = [summary(preds[k],y,cuts)[1] for k in ("flat","nested")]
    d = right-left
    swap = np.asarray([0,1,3,2],dtype="u1")[y]
    impacts = [summary(preds[k],swap,cuts)[1][:,2]-m[:,2] for k,m in zip(("flat","nested"),(left,right))]
    values = np.column_stack([d.mean(axis=1),d,d.mean(axis=1)<0,*impacts])
    info = family_interval(values,groups)
    info["columns"] = ["mean","whole","core","enhancing","loss_fraction","changed_flat","changed_nested"]
    info["review"] = group_review(preds["flat"],preds["nested"],y,groups)
    info["adopt"] = bool(report["change"]["adopt"] and info["interval"][0][0]>0 and info["equal"][0]>0)
    return info
