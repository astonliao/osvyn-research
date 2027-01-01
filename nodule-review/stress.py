"""Local deletion audit on two sets of already matched, capped scores."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from deletions import profile
from froc import Evidence
from intake import check


def case(x,i):
    check(type(x) is dict and set(x)=={'best','false'})
    pos,neg = x['best'],x['false']
    check(type(pos) is list and type(neg) is list)
    check(all(type(v) in (float,int) and math.isfinite(v)
              for v in neg+[z for z in pos if z is not None]),'finite scores required')
    return Evidence(i,0,np.ones(len(pos)),np.array([-math.inf if z is None else z for z in pos]),
                    np.asarray(neg,dtype=float),0,0)


def audit(rows,limit):
    check(type(rows) is list and rows and all(type(r) is list and len(r)==2 for r in rows))
    arms = [[case(row[j],i) for i,row in enumerate(rows)] for j in range(2)]
    out = profile(*arms,limit)
    for row in out:
        for key in ['lead','target']:
            w = row[key]['example']
            w['first'],w['second'] = w.pop('sphere'),w.pop('multiview')
    return out


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('input',type=Path)
    p.add_argument('--limit',required=True,type=int,help='maximum number of scans to exclude')
    args = p.parse_args()
    print(json.dumps(audit(json.loads(args.input.read_text()),args.limit),indent=2,sort_keys=True))

