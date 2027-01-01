"""Restrict comparisons to a verified set of fully processed scans. Keep codes local."""
from array import array
from collections import defaultdict,Counter
from io import TextIOWrapper,StringIO
import csv
import json
from pathlib import Path
import urllib.request
import zipfile
import numpy as np
from intake import check,sha,fetch
from scans import save,inventory,CANDIDATES

TCIA = 'https://services.cancerimagingarchive.net/nbia-api/services/v1/getSeries?Collection=LIDC-IDRI&Modality=CT'
MAPPING = 'a0012e9e2003c1f06a4827c1027337d01e24062d7b1d883be75a14ed5cdc6146'
EVAL = 'evaluationScript.zip'
ROOT = 'evaluationScript/annotations/'


def references(folder):
    fetch(EVAL,folder)
    fetch('annotations.csv',folder)
    with zipfile.ZipFile(folder/EVAL) as files:
        roster = files.read(ROOT+'seriesuids.csv').decode('ascii').splitlines()
        check(len(set(roster))==len(roster)==888)
        labeled,excluded = ({k:[] for k in roster} for _ in range(2))
        for name,data in [('annotations.csv',labeled),('annotations_excluded.csv',excluded)]:
            b = files.read(ROOT+name)
            if name=='annotations.csv':
                check(b==(folder/name).read_bytes())
            rows = csv.reader(StringIO(b.decode('ascii')))
            check(next(rows)==['seriesuid','coordX','coordY','coordZ','diameter_mm'])
            for k,x,y,z,d in rows:
                values = [float(x),float(y),float(z),float(d)]
                check(k in data and (values[-1]>0 or data is excluded and values[-1]==-1))
                data[k].append(values)
    check(sum(map(len,labeled.values()))==1186)
    return {k:(np.array(labeled[k]).reshape(-1,4),np.array(excluded[k]).reshape(-1,4))
            for k in roster}


def subjects(folder,keys):
    path = folder/'groups.json'
    if path.is_file():
        pairs = json.loads(path.read_text())
    else:
        with urllib.request.urlopen(TCIA,timeout=45) as r:
            rows = json.loads(r.read(4_000_000))
        pairs = sorted({(row['SeriesInstanceUID'],row['PatientID'])
                        for row in rows if row['SeriesInstanceUID'] in keys})
    check(sha(json.dumps(pairs).encode())==MAPPING,'series membership changed')
    m = dict(pairs)
    check(set(keys)==set(m) and len(m)==888 and len(set(m.values()))==887)
    if not path.is_file():
        save(path,pairs)
    return m


def candidates(folder,keys,example=False):
    name = EVAL if example else CANDIDATES
    inner = 'evaluationScript/exampleFiles/submission/sampleSubmission.csv' if example else 'candidates_V2.csv'
    fetch(name,folder)
    rows = {k:array('d') for k in keys}
    with zipfile.ZipFile(folder/name) as f, f.open(inner) as raw, TextIOWrapper(raw,encoding='ascii',newline='') as fp:
        source = csv.reader(fp)
        check(next(source)==['seriesuid','coordX','coordY','coordZ','probability' if example else 'class'])
        for k,x,y,z,v in source:
            if k in rows:
                rows[k].extend(map(float,(x,y,z,v)))
    out = {}
    for k,r in rows.items():
        mat = np.frombuffer(r,dtype=np.float64).reshape(-1,4)
        check(len(mat)>0 and np.isfinite(mat).all(),'incomplete candidate coverage')
        if not example:
            check(np.isin(mat[:,3],[0.,1.]).all())
        out[k] = mat
    return out


def partitions(cache,groups):
    table = {}
    for i in range(4):
        for j,(code,_,_) in enumerate(inventory(i,cache)):
            check(code in groups and code not in table,'duplicate or unknown scan')
            table[code] = (i,j)
    held = {groups[k] for k,(i,_) in table.items() if i>=2}
    split = {}
    for k in table:
        person = groups[k]
        split[k] = ('held' if person in held else
                    'dev' if int(sha(person.encode()),16)%5==0 else 'fit')
    chosen = {a:{groups[k] for k in table if split[k]==a} for a in ['fit','dev','held']}
    check(all(chosen.values()) and sum(map(len,chosen.values()))==len(set.union(*chosen.values())))
    return table,split


def load(cache,blocks,part):
    check(part in ('fit','dev','held'))
    ref = references(cache)
    groups = subjects(cache,ref)
    table,split = partitions(cache,groups)
    keys = [k for k in table if split[k]==part]
    points = candidates(cache,keys)
    files = {}
    result = []
    for k in keys:
        i,j = table[k]
        row = points[k]
        root = blocks/str(i)
        if i not in files:
            files[i] = json.loads((root/'receipt.json').read_text())
        m = files[i]['members'][j]
        check(m['positions']==len(row) and m['centers']==sha(row[:,:3].tobytes()))
        b = (root/('%03d.bin'%j)).read_bytes()
        check(sha(b)==m['features'])
        result.append((groups[k],i,row,ref[k],np.frombuffer(b,dtype='u1').reshape(len(row),3,37)))
    return result
