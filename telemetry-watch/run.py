"""Reproduce the frozen study and report exploratory diagnostics separately."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

import challenge
import operator_test
import inspect_results
import sensitivity
import streams
import study

ROOT = Path(__file__).resolve().parent


def normalize(x):
    if isinstance(x,float):
        return round(x,8)
    if isinstance(x,dict):
        return {k:normalize(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):
        return [normalize(v) for v in x]
    return x


def digest(report):
    blob = json.dumps(normalize(report),sort_keys=True,allow_nan=False,separators=(',',':'))
    return hashlib.sha256(blob.encode()).hexdigest()


def summary(dev,test,stress,curves):
    return dict(full_digests={k:digest(v) for k,v in
                zip(('dev','test','challenge','sensitivity'),(dev,test,stress,curves))},
                selected_dev={k:dev['measurements'][k] for k in (dev['controls'],dev['candidate'])},
                comparison={k:v for k,v in test.items() if k!='channel_ledger'},robustness=stress,
                uncertainty=curves['comparisons'])


def build(folder):
    if np.__version__!='2.0.2':
        raise ValueError('Use NumPy 2.0.2')
    for fn in ['test.py','operator_test.py']:
        subprocess.run([sys.executable,'-W','error','-B',str(ROOT/fn)],check=True)
    folder.mkdir(exist_ok=True,parents=True)
    cache = folder/'cache'
    cache.mkdir(exist_ok=True)
    t = time.monotonic()
    dev = study.development(cache)
    study.dump(folder/'dev.json',dev)
    print('Development selection',dev['candidate'],dev['controls'],flush=True)
    test = study.evaluate(cache,dev)
    study.dump(folder/'test.json',test)
    stress = challenge.run(cache,dev,test,folder)
    study.dump(folder/'challenge.json',stress)
    curves = sensitivity.run(cache,dev,test)
    study.dump(folder/'sensitivity.json',curves)
    operator_test.demonstrate(folder,dev)
    elapsed = time.monotonic()-t
    if normalize(summary(dev,test,stress,curves))!=json.loads((ROOT/'reference.json').read_text()):
        raise ValueError('Replay mismatch. Inspect the four reports for input, version or numerical drift.')
    for name,row in stress['controls'].items():
        print(name,row['hits'],'events',row['false'],'false',round(row['mean_delay'],2),'mean minutes')
    inspect_results.write(folder)
    print('Frozen comparison and separate stress checks verified.',round(elapsed,1),'seconds')
    print('Output',folder.absolute())


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=Path('replay'))
    args = parser.parse_args()
    if args.directory.exists() and any(p.name!='cache' for p in args.directory.iterdir()):
        raise SystemExit('Use a fresh output path or one containing only the input cache.')
    build(args.directory)
