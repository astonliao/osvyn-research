"""Inspect the top score tie after training."""
import hashlib
from pathlib import Path
import numpy as np
import torch
import evaluate as ev
import model
import route


def activation_test(cache,out):
    ev.verify(out)
    test = model.Dataset(cache,'test',set())
    with np.load(out/'test.npz',allow_pickle=False) as z:
        p = z['p'].mean(0)
    tied = p==p.max()
    flags = []
    for seed in model.SEEDS:
        net = model.load_net(out/f'model-{seed}.npz')
        records = []
        def collect(layer,args,result):
            records.extend((result==0).all(dim=1).cpu().tolist())
        handle = net.head[1].register_forward_hook(collect)
        # One original and one reversed call per minibatch, in that order.
        dead = []
        for chunk in test.x.split(128):
            records.clear()
            model.predict(net,chunk)
            dead.extend(np.asarray(records).reshape(2,len(chunk)).all(0))
        handle.remove()
        flags.append(dead)
    silent = np.all(flags,axis=0)
    return dict(maximum=float(p.max()),at_maximum=int(tied.sum()),silent=int(silent.sum()),
                both=int(sum(tied&silent)),silent_per_model=np.sum(flags,axis=1).tolist(),
                positions=np.flatnonzero(tied)[:3].tolist())



def check(folder):
    result = activation_test(folder/'curves',folder/'fit')
    if (result['at_maximum'],result['silent'],result['both'])!=(208,208,208):
        raise ValueError('The score tie did not reproduce')
    print(result)


if __name__=='__main__':
    import sys
    check(Path(sys.argv[1]))
