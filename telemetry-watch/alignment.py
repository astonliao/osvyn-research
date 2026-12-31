"""Optional verification of forecast timestamps against the authors' stored smoothed errors."""
from pathlib import Path
import math
import json
import sys

import streams


def reconstruct(test,forecast,shift):
    decay = 104/106
    numerator = denominator = 0.
    out = []
    for i,p in enumerate(forecast):
        numerator = numerator*decay+abs(test[i+shift]-p)
        denominator = denominator*decay+1
        out.append(numerator/denominator)
    return out


def compare(test,pred,stored,name):
    if len(pred)!=len(stored):
        raise ValueError('Unexpected error vector length')
    shifts = {}
    for i in (249,250,251):
        values = reconstruct(test,pred,i)
        tail = max(abs(x-y) for x,y in zip(stored[250:],values[250:]))
        if name!='C-2':
            values[:250] = [math.fsum(values[:500])/500]*250
        shifts[i] = [tail,max(abs(x-y) for x,y in zip(stored,values))]
    return shifts


def run(cache,meta,locked):
    result = {}
    for name,(m,n,_) in sorted(meta.items()):
        _,te,p = streams.stream(cache,name,m,n,locked)
        raw = streams.get(streams.BASE+'data/data/2018-05-19_15.00.10/smoothed_errors/'+name+'.npy')
        stored = streams.read_array(raw,1)
        result[name] = dict(sha=streams.sha(raw),alignment=compare(te,p,stored,name))
        print(name,result[name]['alignment'][250],flush=True)
    return result


if __name__=='__main__':
    cache = Path(sys.argv[1])
    meta = streams.catalog((cache/'labels.csv').read_bytes())
    lock = json.loads((streams.ROOT/'sources.json').read_text())
    result = run(cache,meta,lock)
    dest = cache.parent/'alignment.json'
    dest.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print('Agreement at 1e-7',sum(v['alignment'][250][1]<=1e-7 for v in result.values()),len(result))
