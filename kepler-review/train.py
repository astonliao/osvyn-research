"""Stage 1. No test features, labels, predictions or score computation here."""
import json
from pathlib import Path
import numpy as np
import model


def train(cache,out):
    cache.mkdir(exist_ok=True,parents=True)
    out.mkdir(exist_ok=True,parents=True)
    stars, pre = model.inventory(cache)
    print('inventory',pre,flush=True)
    d = model.Dataset(cache,'train',stars['val'] | stars['test'])
    v = model.Dataset(cache,'val',stars['test'])
    model.independent(d,v)
    report = dict(archived=pre,train=d.summary(),calibration=v.summary(),seeds={})
    print('purged',report,flush=True)
    scores = []
    for seed in model.SEEDS:
        net, info = model.fit(d,seed)
        score = model.predict(net,v.x)
        file = out / f'model-{seed}.npz'
        model.save_net(net,file)
        np.testing.assert_array_equal(score,model.predict(model.load_net(file),v.x))
        scores.append(score)
        report['seeds'][seed] = info
    np.savez(out/'validation.npz', ids=v.ids, labels=v.types, p=np.stack(scores))
    (out/'training.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    import sys
    train(*map(Path,sys.argv[1:]))
