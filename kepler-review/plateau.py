"""Find exact score ties before and after ensembling, using unrounded row-aligned probabilities."""
import argparse
import base64
from collections import Counter
import csv
import json
import math
from pathlib import Path
import struct


def describe(values):
    counts = Counter(values)
    return dict(distinct=len(counts),largest=max(counts.values()),at_maximum=counts[max(counts)])


def inspect(names, rows):
    if not 2<=len(names)<=32 or len(set(names))!=len(names) or any(not k.strip() for k in names):
        raise ValueError('Supply 2 to 32 distinct nonempty model names')
    columns = [[] for _ in names]
    for i,row in enumerate(rows):
        if len(row)!=len(names):
            raise ValueError(f'Inconsistent width at observation {i+1}')
        for j,value in enumerate(row):
            x = float(value)
            if not math.isfinite(x) or not 0<=x<=1:
                raise ValueError(f'Invalid probability at observation {i+1}')
            columns[j].append(x)
    n = len(columns[0])
    if n<2:
        raise ValueError('Need at least two observations')
    def pooled(cols):
        return describe(math.fsum(v)/len(cols) for v in zip(*cols))
    tops = [max(c) for c in columns]
    histogram = Counter(sum(x==t for x,t in zip(row,tops)) for row in zip(*columns))
    return dict(rows=n,members={k:describe(c) for k,c in zip(names,columns)},
                mean=pooled(columns),simultaneous_maxima=[histogram[i] for i in range(len(names)+1)],
                without={k:pooled(columns[:j]+columns[j+1:]) for j,k in enumerate(names)})


def demo():
    data = json.loads(Path(__file__).with_name('outputs.json').read_text())
    raw = base64.b64decode(data['test'],validate=True)
    n = 1574
    flat = struct.unpack('<'+str(3*n)+'f',raw)
    return inspect(['19','47','83'],zip(flat[:n],flat[n:2*n],flat[2*n:]))


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader = csv.reader(f,strict=True)
        names = [k.strip() for k in next(reader,[])]
        return inspect(names,reader)


def repeat(folder):
    import numpy as np
    results = {}
    for label,key,count in [('test','p',1574),('relu','qp',2051),('leaky','qp',2051)]:
        with np.load(folder/'fit'/(label+'.npz'),allow_pickle=False) as z:
            a = z[key]
            if a.shape!=(3,count):
                raise ValueError('Unexpected replay shape')
            results[label] = inspect(['19','47','83'],a.T)
    if results['test']!=demo():
        raise ValueError('Archived and recomputed ties differ')
    return results


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--csv',type=Path)
    mode.add_argument('--replay',type=Path)
    args = cli.parse_args()
    print(json.dumps(read_csv(args.csv) if args.csv else repeat(args.replay) if args.replay else demo(),indent=2))
