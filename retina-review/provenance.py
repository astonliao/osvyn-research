"""Quantify hidden display copies separately from training or prediction."""
import collections
import json
import random
from pathlib import Path
import numpy as np
import measure
import pixel


def paired(root,arm):
    if arm=='fit':
        raise ValueError('No visualization used for training')
    table,contrast = [],[]
    for key in measure.ids(root,arm):
        x,y = [measure.image(root/(key+suffix)) for suffix in ['.raw','.marked']]
        table.append([pixel.features(x),pixel.features(y)])
        refs = measure.references(root,key).reshape(-1,measure.H,measure.W)
        edges = np.logical_or.reduce([measure.rim(m,2) for m in refs])
        row,col = np.where(refs.any(0))
        box = np.zeros_like(edges)
        box[max(0,row.min()-10):row.max()+11,max(0,col.min()-10):col.max()+11] = True
        dif = np.abs(x.astype(np.int16)-y).mean(2)
        contrast.append([float(dif[edges].mean()),float(dif[box & ~edges].mean())])
    return table,np.array(contrast)


def flags(table,metric,threshold):
    x = np.array([[[d[metric] for d in view] for view in pair] for pair in table])
    return x>=threshold


def select(table):
    choices = []
    for name in sorted(table[0][0][0]):
        vals = np.array([[[d[name] for d in v] for v in pair] for pair in table])
        unique = np.unique(vals)
        cuts = [float(unique[0]-1),*list((unique[:-1]+unique[1:])/2),float(unique[-1]+1)]
        for cut in cuts:
            test = vals>=cut
            sensitivity = test[:,1].mean(0)
            specificity = 1-test[:,0].mean(0)
            bacc = (sensitivity+specificity)/2
            choices.append((float(-bacc.min()),float(-bacc.mean()),float(-specificity.mean()),name,float(cut)))
    *_,name,cut = min(choices)
    return dict(metric=name,threshold=cut)


def score(table,contrast,rule):
    detected = flags(table,**rule)
    people = len(table)//2
    rng = np.random.default_rng(827)
    boot = rng.integers(people,size=(2000,people))
    def summarize(x):
        draws = x.reshape(people,2).mean(1)[boot].mean(1)
        return [float(x.mean()),*np.quantile(draws,[.025,.975]).tolist()]
    report = {}
    passes = True
    for index,condition in enumerate(['native_reduction','jpeg80']):
        tp,fp = detected[:,1,index],detected[:,0,index]
        report[condition] = dict(eyes=len(table),caught=int(tp.sum()),false_alerts=int(fp.sum()),
                                 sensitivity=summarize(tp),false_rate=summarize(fp))
        passes = passes and tp.mean()>=.95 and fp.mean()<=.02
    a,b = contrast.T
    report.update(passes=bool(passes),boundary=summarize(a),nearby=summarize(b),
                  boundary_difference=summarize(a-b),larger_at_boundary=int((a>b).sum()))
    return report


def split_demo(root):
    hashes = json.loads((root/'progress.json').read_text())
    files = sorted((key.split('.')[0],entry[0]) for key,entry in hashes.items()
                   if key.endswith(('.raw','.marked')))
    if len(files)!=976:
        raise ValueError('Unexpected exposure')
    byte_counts = collections.Counter(v for _,v in files)
    counts = []
    people = sorted({k[:-2] for k,v in files})
    for seed in range(100):
        rng = random.Random(1000+seed)
        perm = rng.sample(files,len(files))
        test,train = perm[:195],perm[195:]
        selected = set(rng.sample(people,49))
        def shared(a,b):
            eyes = {k for k,_ in b}
            participants = {k[:-2] for k,_ in b}
            return [sum(k in eyes for k,_ in a),sum(k[:-2] in participants for k,_ in a)]
        counts.append(shared(test,train))
        if shared([p for p in files if p[0][:-2] in selected],
                  [p for p in files if p[0][:-2] not in selected]) != [0,0]:
            raise ValueError('Participant crossover')
    a = np.array(counts)
    return dict(unique=len(byte_counts),paths=len(files),repeated_bytes=sum(v-1 for v in byte_counts.values()),
                author_path_pairs=488,file_test=195,person_test=196,permutations=100,
                mean_exposed=a.mean(0).tolist(),minimum=a.min(0).tolist(),maximum=a.max(0).tolist(),
                grouped_exposed=[0,0])


def development(root):
    table,contrast = paired(root,'development')
    rule = select(table)
    return dict(rule=rule,evidence=score(table,contrast,rule))


if __name__=='__main__':
    import sys
    print(json.dumps(development(Path(sys.argv[1])),indent=2))
