"""Equal-size experiments. C++ processes for model training receive no evaluation records."""
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import numpy as np
from intake import check,sha
from inputs import load
from scans import save
from sampling import ARMS
import froc

SEEDS = (107,293,499)
HERE = Path(__file__).resolve().parent


def build(name):
    subprocess.run(['clang++','-std=c++17','-O2','-ffp-contract=off','-pedantic-errors',
                    '-Wall','-Wextra','-Werror',str(HERE/'boost.cpp'),'-o',str(name)],check=True)


def fit(exe,model,x,y,seed):
    check(x.dtype==np.uint8 and x.shape==(len(y),37) and np.isin(y,[0,1]).all())
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)/'training.dat'
        np.column_stack([y.astype('u1'),x]).tofile(path)
        raw = subprocess.check_output([str(exe.resolve()),'fit',str(path),str(model),str(seed)],text=True)
    loss = list(map(float,raw.splitlines()))
    check(len(loss)==96 and np.isfinite(loss).all())
    return dict(model=sha(model.read_bytes()),loss=loss)


def apply(exe,path,x):
    check(x.dtype==np.uint8 and x.shape[1]==37)
    with tempfile.TemporaryDirectory() as temp:
        samples,target = (Path(temp)/k for k in ('inputs.dat','predictions.dat'))
        x.tofile(samples)
        subprocess.run([str(exe.resolve()),'apply',str(samples),str(path),str(target)],check=True)
        p = np.fromfile(target,dtype=np.float64).reshape(-1,3)
    check(p.shape==(len(x),3) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all())
    return p


def replay(path,features,expected):
    """Separate traversal of every fitted tree for a sampled set of candidates."""
    import math
    words = path.read_text().split()
    check(len(words)==1+96*31*3)
    initial = float(words[0])
    check(math.isfinite(initial))
    trees = np.array(list(map(float,words[1:]))).reshape(96,31,3)
    check(np.isfinite(trees).all())
    maximum = 0.
    subset = np.unique(np.linspace(0,len(features)-1,min(len(features),97)).astype(int))
    for i in subset:
        y = initial
        for j,t in enumerate(trees):
            k = 0
            for _ in range(5):
                feature,threshold,z = t[k]
                if feature<0:
                    break
                k = 2*k+(1 if int(features[i,int(feature)])<=threshold else 2)
            check(feature==-1 and abs(z)<=3.)
            y += .1*z
            if j%32==31:
                maximum = max(maximum,abs(1/(1+math.exp(-y))-float(expected[i,j//32])))
    check(maximum<1.e-12,'independent traversal failed')
    return float(maximum)


def predict(folder,data,arm,lock):
    x = np.concatenate([r[4][:,ARMS.index(arm)] for r in data])
    p,errors = [],[]
    for info,seed in zip(lock[arm],SEEDS):
        model = folder/f'{arm}-{seed}.model'
        check(sha(model.read_bytes())==info['model'] and info['seed']==seed)
        values = apply(folder/'boost',model,x)
        errors.append(replay(model,x,values))
        p.append(values)
    check(len(p)==3)
    return np.stack(p),errors


def train(cache,blocks,folder):
    folder.mkdir(exist_ok=False)
    build(folder/'boost')
    data = load(cache,blocks,'fit')
    y = np.concatenate([r[2][:,3] for r in data])
    locks = {}
    for a,arm in enumerate(ARMS):
        x = np.concatenate([r[4][:,a] for r in data])
        locks[arm] = []
        for seed in SEEDS:
            path = folder/f'{arm}-{seed}.model'
            result = fit(folder/'boost',path,x,y,seed)
            locks[arm].append(dict(result,seed=seed))
            print('Fitted',arm,seed,'96 trees, final loss',round(result['loss'][-1],6),flush=True)
        del x
    info = dict(fit_scans=len(data),fit_people=len({v[0] for v in data}),fit_candidates=len(y),
                training_positive=int(y.sum()),arms=locks)
    save(folder/'train.json',info)
    del data
    data = load(cache,blocks,'dev')
    choices,results = {},{}
    for arm in ARMS:
        p,err = predict(folder,data,arm,locks)
        stages = [froc.report(froc.score(data,p[:,:,j].mean(axis=0)),False) for j in range(3)]
        j = max(range(3),key=lambda t:stages[t]['average'])
        choices[arm] = j
        results[arm] = dict(stages=stages,iterations=32*(j+1),check_error=err,digest=sha(p.tobytes()))
    baseline = max(('multiview','axial'),key=lambda arm:results[arm]['stages'][choices[arm]]['average'])
    save(folder/'development.json',dict(results=results,choices=choices,baseline=baseline,
                                       models=sha((folder/'train.json').read_bytes())))
    print('Development selection',baseline,choices,flush=True)


if __name__=='__main__':
    import sys
    train(*map(Path,sys.argv[1:]))
