"""Audit score re-encoding for capped evaluation. All conversions occur locally."""
import argparse
import json
from pathlib import Path
import zlib
import numpy as np
from froc import RATES,operating,score
from intake import check
from matching import cap_mask


def partition(scores,lengths):
    check(len(lengths)>0 and all(type(x) is int and x>=0 for x in lengths) and sum(lengths)==len(scores))
    check(scores.ndim==1 and np.isfinite(scores).all())
    parts = np.split(scores,np.cumsum(lengths)[:-1])
    return np.concatenate([cap_mask(p) for p in parts])


def unsigned(n):
    for width in (1,2,4,8):
        if n<1<<(8*width):
            return '<u'+str(width)
    raise ValueError('too many levels')


def ranks(scores,lengths):
    keep = partition(scores,lengths)
    vals,idnum = np.unique(scores[keep],return_inverse=True)
    out = np.zeros(len(scores),dtype=unsigned(len(vals)))
    out[keep] = idnum+1
    check(np.array_equal(partition(out,lengths),keep),'lost the cap')
    check(np.array_equal(vals[out[keep].astype(int)-1],scores[keep]),'rank inversion')
    return out


def compress(scores,keep,thresholds):
    """Smallest contiguous grouping containing all required accepted prefixes."""
    active = scores[keep]
    # A different cut in the same gap can require the same boundary.
    unique = np.unique(active)
    if not len(unique):
        return np.zeros(len(scores),dtype=np.uint8),[]
    edges = sorted({int(v) for v in np.searchsorted(unique,thresholds,side='right') if 0<v<len(unique)})
    split = unique[edges]
    out = np.zeros(len(scores),dtype=unsigned(len(edges)+1))
    out[keep] = 1+np.searchsorted(split,active,side='right')
    for i in edges:
        check(np.any((unique[i-1]<=thresholds)&(thresholds<unique[i])),'redundant boundary')
    return out,edges


def payload(x):
    raw = x.tobytes()
    compressed = zlib.compress(raw,9)
    check(zlib.decompress(compressed)==raw)
    return dict(bytes=len(raw),deflated=len(compressed),distinct=int(len(np.unique(x))))


def confirm(data,x):
    lengths = [len(r[2]) for r in data]
    raw = score(data,x)
    kept = partition(x,lengths)
    thresholds = operating(raw)[3]
    codes = ranks(x,lengths)
    tiny,edges = compress(x,kept,thresholds)
    summary = dict(candidates=len(x),retained=int(kept.sum()),required_boundaries=len(edges),
                   witnesses=len(edges),minimum_rank_bits=int(codes.max()).bit_length())
    baseline = np.logical_and(x[:,None]>thresholds,kept[:,None])
    for name,v in [('raw',x),('rank',codes),('fixed',tiny),('single',x.astype('<f4')),('half',x.astype('<f2'))]:
        # Evaluate the actual saved bytes using double comparison on re-import.
        restored = np.frombuffer(v.tobytes(),dtype=v.dtype).astype('float64')
        cur = score(data,restored)
        current = operating(cur)
        selected = (restored[:,None]>current[3])&partition(restored,lengths)[:,None]
        lost = (baseline!=selected).sum(axis=0)
        if name in ('rank','fixed','raw'):
            check(not lost.any() and np.array_equal(current[0],operating(raw)[0]),'changed threshold')
        summary[name] = dict(payload=payload(v),changed_marks=lost.tolist(),
                             sensitivity=current[0].tolist(),kept=sum(r.kept for r in cur))
    return summary


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('input',type=Path,help='JSON list of lists, one list of scores per scan')
    args = p.parse_args()
    items = json.loads(args.input.read_text())
    check(type(items) is list and all(type(v) is list and all(type(a) in (int,float) for a in v) for v in items))
    arr = np.array([v for seq in items for v in seq],dtype='float64')
    z = ranks(arr,list(map(len,items)))
    start = 0
    result = []
    for line in items:
        result.append(z[start:start+len(line)].tolist())
        start += len(line)
    print(json.dumps(result))
