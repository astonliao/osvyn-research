"""Diagnostic only. Nothing in this script changes the fitted release or calibration."""
import json
from pathlib import Path
import numpy as np
import model
import evaluate as ev


def exchange(all_train,clean,seed):
    rng = np.random.default_rng(seed)
    keep = np.ones(len(clean),dtype=bool)
    for y in range(3):
        count = int(sum((~clean)&(all_train.types==y)))
        idx = np.flatnonzero(clean&(all_train.types==y))
        keep[rng.choice(idx,count,replace=False)] = False
    np.testing.assert_array_equal(np.bincount(all_train.types[keep]),np.bincount(all_train.types[clean]))
    return np.flatnonzero(keep)


def measure(ids,y,clean,exposed):
    units = np.unique(ids)
    bins = np.searchsorted(units,ids)
    def average(values):
        return np.bincount(bins,weights=values)/np.bincount(bins)
    r = {}
    for key,fn in [('accuracy',lambda p:average((p>=.5)==y)),
                   ('brier',lambda p:average((p-y)**2))]:
        a,b = fn(clean),fn(exposed)
        r[key] = dict(clean=float(a.mean()),exposed=float(b.mean()),change=ev.paired(b-a))
    return r


def run(cache,out):
    ev.verify(out)
    stars,_ = model.inventory(cache)
    all_train = model.Dataset(cache,'train',stars['test'])
    val = model.Dataset(cache,'val',stars['test'])
    clean = ~np.isin(all_train.ids[:,0],list(stars['val']))
    sel = np.isin(val.ids[:,0],all_train.ids[~clean,0])
    if set(all_train.ids[:,0])&stars['test'] or set(val.ids[:,0])&stars['test']:
        raise ValueError('Test contamination')
    info = json.loads((out/'training.json').read_text())
    assert sum(clean)==info['train']['n']
    with np.load(out/'validation.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(val.ids,z['ids'])
        baseline = z['p'][:,sel]
    exposed = []
    logs = {}
    for seed in model.SEEDS:
        subset = exchange(all_train,clean,seed)
        net, logs[seed] = model.fit(all_train,seed,subset)
        exposed.append(model.predict(net,val.x[sel]))
    exposed = np.stack(exposed)
    np.savez(out/'exposed.npz',p=exposed,sel=sel)
    ids = val.ids[sel,0]
    labels = val.types[sel]==2
    results = {str(k):measure(ids,labels,a,b) for k,a,b in zip(model.SEEDS,baseline,exposed)}
    results['ensemble'] = measure(ids,labels,baseline.mean(0),exposed.mean(0))
    ev.save(out/'diagnostic.json',dict(rows=len(ids),stars=len(set(ids)),
             matched=int(sum(clean)),swaps=int(sum(~clean)),results=results))
    ev.save(out/'diagnostic-training.json',logs)


if __name__=='__main__':
    import sys
    run(*map(Path,sys.argv[1:]))
