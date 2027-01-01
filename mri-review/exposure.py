"""Controlled, balanced training exposure to near-copy mates. Fit records only."""
from collections import Counter
import json
from pathlib import Path
import numpy as np

from reader import Cache,require,SHAPE,digest
from separation import indices,read_assignment
from pipeline import write

DESIGNS = ((701,101),(709,103))


def cohort(cache,folder):
    record = json.loads((cache.root/"native-private.json").read_text())
    require(digest((cache.root/"native-private.json").read_bytes())==
            json.loads((folder/"screen.json").read_text())["native_digest"],"unverified source relationships")
    assignment = read_assignment(folder)
    fit = set(indices(assignment,0))
    families = assignment["family"]
    sizes = Counter(families)
    pairs = sorted((i,j) for i,j,_,c in record["edges"] if c>.999999 and
                   i in fit and j in fit and families[i]==families[j] and sizes[families[i]]==2)
    require(len(pairs)==53 and len(set(i for pair in pairs for i in pair))==106,"source group changed")
    return pairs,sorted(fit),families


def design(pairs,fit,families,seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pairs)).tolist()
    chosen = [pairs[i] for i in order[:-1]]
    anchors,mates = map(list,zip(*(p if rng.integers(2) else p[::-1] for p in chosen)))
    sentinel = list(pairs[order[-1]])
    outside = sorted(set(fit)-set(anchors+mates+sentinel))
    require(len(outside)==150,"missing background cases")
    common = rng.choice(outside,size=102,replace=False).tolist()
    arms = [common+mates[:26],common+mates[26:]]
    observed = {families[i] for i in anchors}
    require(len(observed)==52 and observed=={families[i] for i in mates} and
            all(families[i]==families[j] for i,j in zip(anchors,mates)),"unpaired relatives")
    require(len(set(anchors+mates+sentinel+common))==208 and
            set(anchors+mates+sentinel+common)<=set(fit),"evaluation or duplicate case")
    require(not observed.intersection(families[i] for i in sentinel+common) and
            families[sentinel[0]] not in {families[i] for i in common},"unexpected sibling exposure")
    return dict(arms=arms,anchors=anchors,mates=mates,sentinel=sentinel,common=common)


def train_pair(cache,plan,seed,dest):
    import network as net
    counts = sum(np.bincount(cache.get(i,"y").ravel(),minlength=4) for i in plan["common"])
    require(counts.min()>0,"missing shared class")
    weights = np.sqrt(counts.sum()/(4*counts)).tolist()
    results = []
    for side,ids in enumerate(plan["arms"]):
        out = dest/str(side)
        out.mkdir()
        x = np.empty((128,SHAPE[0],4,*SHAPE[1:]),dtype="u1")
        y = np.empty((128,*SHAPE),dtype="u1")
        for j,i in enumerate(ids):
            x[j] = cache.get(i,"x").transpose(1,0,2,3)
            y[j] = cache.get(i,"y")
        results.append(net.fit(x.reshape(-1,4,*SHAPE[1:]),y.reshape(-1,*SHAPE[1:]),
                               weights,"flat",seed,out))
        del x,y
    for key in ("initial","batches","updates","parameters"):
        require(results[0][key]==results[1][key],"unequal training budget")
    require(results[0]["updates"]==1240,"wrong number of updates")
    return dict(runs=results,weights=weights,shared_counts=counts.tolist())


def predict(cache,ids,path,sha):
    import network as net
    net.setup()
    model = net.restore(path,sha)
    out = []
    with net.torch.no_grad():
        for i in ids:
            x = net.torch.from_numpy(cache.get(i,"x").transpose(1,0,2,3).copy()).float()/255
            z = model(x)
            require(net.torch.isfinite(z).all().item(),"nonfinite prediction")
            out.append(z.softmax(1).argmax(1).numpy().astype("u1"))
    return np.stack(out)


def orient(left,right):
    require(left.shape==right.shape and len(left)==54,"expected 52 anchors plus two sentinels")
    return (np.concatenate([left[:26],right[26:52]]),
            np.concatenate([right[:26],left[26:52]]))


def measure(plan,outputs,y):
    from measure import summary
    from recheck import raw_dice
    a,b = orient(*outputs)
    ma,sa = summary(a,y[:52],None)
    mb,sb = summary(b,y[:52],None)
    independent = []
    for i,mask in enumerate(y):
        row = []
        for values in outputs:
            row.append([float(raw_dice(values[i]>=k,mask>=k)) for k in (1,2,3)])
        independent.append(row)
    other = np.array(independent)
    for i,anchor in enumerate(plan["anchors"]):
        side = int(i>=26)
        require(anchor not in plan["arms"][side] and plan["mates"][i] in plan["arms"][side] and
                plan["mates"][i] not in plan["arms"][1-side],"wrong orientation")
        require(np.array_equal(sa[i],other[i,side]) and np.array_equal(sb[i],other[i,1-side]),
                "independent scoring disagreement")
    d = sa-sb
    per = d.mean(axis=1)
    quartiles = [g["mean"]-h["mean"] for g,h in zip(ma["groups"],mb["groups"])]
    sentinel = other[52:].mean(axis=(0,2))
    return dict(allowed=ma,blocked=mb,effect=float(per.mean()),by_region=d.mean(axis=0).tolist(),
                wins=int(sum(per>0)),losses=int(sum(per<0)),worst=float(per.min()),
                by_volume=quartiles,worst_group=min(quartiles),
                by_network_side=[float(per[:26].mean()),float(per[26:].mean())],
                sentinel_means=sentinel.tolist(),sentinel_difference=float(sentinel[0]-sentinel[1]),
                prediction_digests=[digest(z.tobytes()) for z in outputs]),d


def combine(data):
    keys = sorted(set().union(*(rows.keys() for rows in data)))
    draws = np.random.default_rng(733).integers(len(keys),size=(5000,len(keys)))
    boot,point = [],[]
    for rows in data:
        values = np.stack([rows.get(k,np.zeros(3)) for k in keys])
        active = np.asarray([k in rows for k in keys],dtype=int)
        denom = active[draws].sum(axis=1,keepdims=True)
        require(denom.min()>0,"resample has no records for a design")
        boot.append(values[draws].sum(axis=1)/denom)
        point.append(float(values.sum(axis=0).mean()/active.sum()))
    mean = float(np.mean(point))
    deltas = np.mean(boot,axis=0)
    lo,hi = np.quantile(deltas.mean(axis=1),[.025,.975]).tolist()
    return dict(families=len(keys),anchor_evaluations=sum(map(len,data)),by_design=point,mean=mean,
                interval=[lo,hi],by_region_interval=np.quantile(deltas,[.025,.975],axis=0).tolist(),
                passed=bool(mean>=.03 and min(point)>0 and lo>0))


def run(root,folder,dest,stage):
    cache = Cache(root)
    require((folder/"test.json").is_file(),"finish primary evaluation first")
    pair_list,fit,families = cohort(cache,folder)
    if stage=="train":
        dest.mkdir(mode=0o700)
    else:
        require(stage=="score","unknown step")
    out,observations = {},[]
    for design_seed,model_seed in DESIGNS:
        plan = design(pair_list,fit,families,design_seed)
        arm = dest/str(design_seed)
        if stage=="train":
            arm.mkdir()
            write(arm/"fit.json",train_pair(cache,plan,model_seed,arm))
            continue
        ids = plan["anchors"]+plan["sentinel"]
        locks = json.loads((arm/"fit.json").read_text())
        outputs = [predict(cache,ids,arm/str(i)/f"flat-{model_seed}.npz",z["final"])
                   for i,z in enumerate(locks["runs"])]
        y = np.stack([cache.get(i,"y") for i in ids])
        report,d = measure(plan,outputs,y)
        report["fit"] = locks
        out[str(design_seed)] = report
        observations.append({families[i]:row for i,row in zip(plan["anchors"],d)})
    if stage=="score":
        out["combined"] = combine(observations)
        write(dest/"scores.json",out)
        print("Balanced exposure scored",out["combined"],flush=True)


if __name__=="__main__":
    import sys
    run(*map(Path,sys.argv[2:5]),sys.argv[1])
