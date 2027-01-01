"""Deliberately contaminated retrieval diagnostic. Run only after locking all primary predictions."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from inference import family_interval
from measure import summary
from reader import require,SHAPE,digest
from related import matrices
from separation import BASE, read_assignment


def match(scores,same):
    # Use identical similarity values and a common ranking for both. Drop low-ranked unrelated
    # entries to keep the permissive comparison eligible on exactly the same number of masks.
    order = sorted(range(len(scores)),key=lambda i:(-scores[i],i))
    foreign = [i for i in order if not same[i]]
    count = len(order)-len(foreign)
    require(len(foreign)>count,"insufficient unrelated records")
    omit = set(foreign[-count:] if count else [])
    loose = [i for i in order if i not in omit]
    require(loose[0]==order[0] and len(loose)==len(foreign),"candidate budget failure")
    return loose[0],foreign[0],len(loose)


def outcomes(a,b,y,groups,exposed,changed,similarities):
    cuts = np.quantile((y!=0).sum(axis=(1,2,3)),[.25,.5,.75]).tolist()
    # Positive denotes a higher score when related candidates are allowed.
    ma,sa = summary(a,y,cuts)
    mb,sb = summary(b,y,cuts)
    effect = sa-sb
    values = np.column_stack((effect.mean(axis=1),effect))
    report = family_interval(values,groups)
    def subset(where):
        if not where.any():
            return dict(n=0)
        z = values[where]
        f = family_interval(z,np.asarray(groups)[where])
        return dict(n=len(z),positive=int(sum(z[:,0]>0)),negative=int(sum(z[:,0]<0)),
                    matched_switched=int(sum(changed[where])),permit=float(sa[where].mean()),
                    forbid=float(sb[where].mean()),effect=f)
    used = int(values[:,0].argmin())
    contrast = [float(u["mean"]-v["mean"]) for u,v in zip(ma["groups"],mb["groups"])]
    return dict(permit=ma,forbid=mb,exposure=report,exposed=subset(exposed),clean=subset(~exposed),
                replaced=int(changed.sum()),positive=int(sum(values[:,0]>0)),negative=int(sum(values[:,0]<0)),
                changed_voxels=int(np.count_nonzero(a!=b)),changed_masks=int(np.count_nonzero((a!=b).any(axis=(1,2,3)))),
                largest_loss=dict(change=float(values[used,0]),permit=sa[used].tolist(),forbid=sb[used].tolist(),
                                  similarities=similarities[used]),
                worst_quartile=min(contrast),quartiles=contrast,
                pass_prediction=report["mean"][0]>=.05 and report["interval"][0][0]>0)


def diagnostic(cache,folder):
    lock = (folder/"test.json").read_bytes()
    require(json.loads(lock)["verification"]["checked"]==164,"primary predictions first")
    labels = json.loads((cache.root/"label-digests.json").read_text())
    stored = json.loads(Path(__file__).with_name("inputs.json").read_text())
    require(len(labels)==484 and digest((cache.root/"label-digests.json").read_bytes())==stored["label_file"],"wrong reference cache")
    assign = read_assignment(folder)
    families = assign["family"]
    from native import equal_pairs
    pairs = equal_pairs(labels)
    cross = sum(families[i]!=families[j] for i,j in pairs)
    require(not cross,"exact native label copy across source families")
    x = np.empty((484,4,*SHAPE),dtype="u1")
    for i in range(len(x)):
        x[i] = cache.get(i,"x")
    cos = matrices(x)
    del x
    keys = [i for i,k in enumerate(BASE) if k==2]
    groups = [families[i] for i in keys]
    related = []
    chosen = []
    support = []
    similarities = []
    for i in keys:
        same = [g==families[i] for g in families[:256]]
        loose,strict,size = match(cos[i,:256],same)
        require(strict<256 and not same[strict],"linked reference admitted")
        related.append(any(same))
        chosen.append((loose,strict))
        support.append(size)
        similarities.append([float(cos[i,j]) for j in (loose,strict)])
    y = np.stack([cache.get(i,"y") for i in keys])
    a,b = [np.stack([cache.get(pair[k],"y") for pair in chosen]) for k in range(2)]
    changed = np.array([i!=j for i,j in chosen])
    require(sum(related)==json.loads((folder/"screen.json").read_text())["before"]["evaluation_exposed_to_fit"],
            "exposure count changed")
    require(not np.any(changed & ~np.array(related)),"unexposed queries changed")
    result = outcomes(a,b,y,groups,np.array(related),changed,similarities)
    result.update(nominal_fit=256,nominal_evaluation=164,eligible_by_arm=dict(Counter(support)),
                  native_equal_pairs=len(pairs),across_groups=cross,primary_sha=digest(lock))
    require((folder/"test.json").read_bytes()==lock,"primary results changed")
    return result
