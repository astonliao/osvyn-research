"""Post hoc annotation check on independently retrieved DR25 KOI dispositions.
No change to scoring. Keep only a unique, reciprocal host + period + epoch match.
"""
import collections
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
from urllib.parse import urlencode

import numpy as np
import data

QUERY = 'select kepid,kepoi_name,koi_period,koi_time0bk,koi_pdisposition from q1_q17_dr25_koi'


def read_test(cache):
    name = 'test-00000-of-00001'
    spec = json.loads((data.ROOT/'sources.json').read_text())[name]
    raw = data.fetch(cache,name,spec)
    p = 0
    for key,tag,g,l,period in data.records(raw):
        n = struct.unpack_from('<Q',raw,p)[0]
        features = {k:v for _,entry in data.fields(data.one(raw[p+12:p+n+12],1))
                    for (_,k),(_,v) in [list(data.fields(entry))]}
        epoch = struct.unpack('<f',data.one(data.one(features[b'tce_time0bk'],2),1))[0]
        if not math.isfinite(epoch) or period<=0:
            raise ValueError('Invalid ephemeris')
        yield key,tag,period,epoch
        p += n+16


def align(events,others,period_relative,phase):
    candidates = []
    for (k,_),label,period,epoch in events:
        links = []
        for name,p,t,disposition in others.get(k,[]):
            if abs(p-period) <= period_relative*period and abs(math.remainder(t-epoch,period))<=phase*period:
                links.append((name,disposition))
        candidates.append(links)
    counts = collections.Counter(name for links in candidates for name,_ in links)
    return [None if not a else ('ambiguous' if len(a)!=1 or counts[a[0][0]]!=1 else a[0][1])
            for a in candidates]


def compare(folder,raw):
    others = collections.defaultdict(list)
    for r in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))):
        if r['koi_pdisposition'] not in ('CANDIDATE','FALSE POSITIVE'):
            continue
        try:
            p = float(r['koi_period'])
            t = float(r['koi_time0bk'])
        except ValueError:
            continue
        if not (math.isfinite(p) and p>0 and math.isfinite(t)):
            continue
        others[int(r['kepid'])].append((r['kepoi_name'],p,t,r['koi_pdisposition']))
    events = list(read_test(folder/'curves'))
    with np.load(folder/'fit/test.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(z['ids'],[r[0] for r in events])
        score = z['p'].mean(0)
    output = dict(sha256=hashlib.sha256(raw).hexdigest(),source_rows=sum(map(len,others.values())))
    for eps,phase in [(.0001,.01),(.001,.02)]:
        alignment = align(events,others,eps,phase)
        buckets = collections.Counter()
        for (_,tag,_,_),link,p in zip(events,alignment,score):
            status = 'model_agreed' if (tag=='PC')==(p>=.5) else 'model_disagreed'
            if link is None:
                outcome = 'no_match'
            elif link=='ambiguous':
                outcome = 'ambiguous'
            else:
                outcome = 'same_label' if (link=='CANDIDATE')==(tag=='PC') else 'different_label'
            buckets[status+'_'+outcome] += 1
        output[str((eps,phase))] = dict(buckets)
    return output


if __name__=='__main__':
    url = 'https://exoplanetarchive.ipac.caltech.edu/TAP/sync?'+urlencode(dict(query=QUERY,format='csv'))
    raw = subprocess.check_output(['curl','-qfsSL','--max-time','60','--max-filesize','1600000',
                                   '--proto','=https',url])
    print(json.dumps(compare(Path(sys.argv[1]),raw),indent=2,sort_keys=True))
