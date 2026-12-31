"""Use frozen models locally on a group of preprocessed events or replay the held-out queue."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
import data
import evaluate
import model
import route


def inputs(path):
    with open(path,encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            if set(d)!={'kepid','tce_plnt_num','global_view','local_view'}:
                raise ValueError('Expected only identifiers and two folded views')
            k,i = d['kepid'],d['tce_plnt_num']
            if any(type(x) is not int or not 0<x<2**31 for x in (k,i)):
                raise ValueError('Invalid identifier')
            yield (k,i),model.features(np.asarray(d['global_view'],dtype=float),
                                      np.asarray(d['local_view'],dtype=float))


def batch(out,cache,source,output):
    evaluate.verify(out)
    hosts,_ = model.inventory(cache)
    if source:
        items = list(inputs(source))
        if not items:
            raise ValueError('Empty input')
        if any(key[0] in set.union(*hosts.values()) for key,x in items):
            raise ValueError('Known host in external queue')
        keys = [k for k,_ in items]
        x = torch.tensor(np.stack([v for _,v in items]))
    else:
        test = model.Dataset(cache,'test',set())
        keys,x = test.ids,test.x
    predictions = np.stack([model.predict(model.load_net(out/f'model-{seed}.npz'),x)
                            for seed in model.SEEDS])
    scores = predictions.mean(0)
    groups = route.group(((str(k),str(i),float(q),None) for (k,i),q in zip(keys,scores)),False)
    by_host = {g.key:g for g in groups}
    policies = json.loads((out/'calibration.json').read_text())['policies']
    with open(output,'x',newline='') as f:
        w = csv.writer(f)
        w.writerow(['kepid','tce_plnt_num','probability','decision','star_confidence',
                    'action','ensemble_range','review_rule','pooled_rule'])
        for (k,i),p,spread in zip(keys,scores,np.ptp(predictions,axis=0)):
            g = by_host[str(k)]
            modes = ['auto' if route.accept(g,policies[a]) else 'review' for a in ('holm','empirical')]
            w.writerow([int(k),int(i),float(p),'PC' if p>=.5 else 'other',g.confidence,
                        g.action,float(spread),*modes])
    return dict(rows=len(keys),stars=len(groups),
                reviewed=sum(not route.accept(g,policies['holm']) for g in groups))


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output',type=Path)
    ap.add_argument('--directory',type=Path,default=Path('replay'))
    ap.add_argument('--input',type=Path)
    args = ap.parse_args()
    print(batch(args.directory/'fit',args.directory/'curves',args.input,args.output))
