"""Compare spatially concentrated color shifts with a development-selected pixel rule."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageFilter
import pixel
import measure
import provenance


def window_max(a,w):
    # One integral image per score, no per-image learned parameters.
    s = np.pad(a,((1,0),(1,0))).cumsum(0,dtype=np.int64).cumsum(1,dtype=np.int64)
    return int((s[w:,w:]-s[:-w,w:]-s[w:,:-w]+s[:-w,:-w]).max())


def features(a):
    r,g,b = a.astype('int16').transpose(2,0,1)
    sm = np.array(Image.fromarray(a).filter(ImageFilter.BoxBlur(5)),dtype=np.int16)
    sr,sg,sb = sm.transpose(2,0,1)
    x = (np.minimum(r,b)-g)-(np.minimum(sr,sb)-sg)
    mask = (sr>65)&(sg>18)&(r>48)&(g>15)
    z = {}
    for floor in [6,10]:
        y = np.maximum(0,np.where(mask,x,0).astype('int32')-floor)
        for power in [1,2]:
            v = y**power
            for w in [24,40,56]:
                z[f'box{w}_floor{floor}_power{power}'] = window_max(v,w)
    return z


def table(root,arm):
    if arm not in ('development','test'):
        raise ValueError('Require a reserved partition')
    values = []
    for key in measure.ids(root,arm):
        pair = []
        for suffix in ('.raw','.marked'):
            x = measure.image(root/(key+suffix))
            pair.append([features(x),features(pixel.jpeg(x))])
        values.append(pair)
    return values


def single(original,condition):
    return [[[pair[0][condition]],[pair[1][condition]]] for pair in original]


def choose(original,local):
    return dict(primary=provenance.select(original),spatial=provenance.select(local),
                condition=[provenance.select(single(original,j)) for j in range(2)])


def analyze(original,local,rules):
    status = {k:provenance.flags(t,**rules[k]) for k,t in [('primary',original),('spatial',local)]}
    status['condition'] = np.concatenate([provenance.flags(single(original,j),**rules['condition'][j])
                                          for j in range(2)],axis=2)
    n = len(local)
    wrong = {}
    report = {}
    for name,a in status.items():
        fp,tp = a[:,0].sum(0),a[:,1].sum(0)
        wrong[name] = (a[:,0].astype(int)+(~a[:,1])).reshape(n//2,2,2).mean((1,2))
        report[name] = dict(caught=tp.tolist(),false_alerts=fp.tolist(),eyes=n,
                            passes=bool(((tp>=.95*n)&(fp<=.02*n)).all()),
                            errors_per_eye_condition=float(wrong[name].mean()))
    ids = np.random.default_rng(827).integers(n//2,size=(2000,n//2))
    for control in ('primary','condition'):
        delta = wrong['spatial']-wrong[control]
        lo,hi = np.quantile(delta[ids].mean(1),[.025,.975])
        report[control].update(spatial_minus_control=[float(delta.mean()),float(lo),float(hi)],
                               improvement=bool(report['spatial']['passes'] and hi<0))
    return report


def develop(root):
    a,_ = provenance.paired(root,'development')
    b = table(root,'development')
    rules = choose(a,b)
    return dict(rules=rules,comparison=analyze(a,b,rules))
