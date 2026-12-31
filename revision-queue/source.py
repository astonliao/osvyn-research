"""Optional audit from the NASA archive. Emit only binned counts and profiles."""
from bisect import bisect_right
from collections import Counter
import csv
import io
import json
import math
import random
import subprocess
import sys

LABELS = ('FALSE POSITIVE','CANDIDATE')
BINS = {'koi_model_snr':(8,10,15,30,100),'koi_period':(3,10,50,150,300),
        'koi_duration':(1,2,4,8,16),'koi_depth':(100,300,1000,5000,20000),
        'koi_impact':(.3,.6,.9,1,1.2)}
FIELDS = ['kepid','kepoi_name','koi_pdisposition',*BINS]
URL = 'https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+'


def which(k):
    return ('train','train','train','dev','test')[k%5]


def features(row):
    x = str(LABELS.index(row['koi_pdisposition']))
    for name,edges in BINS.items():
        raw = row[name].strip()
        if raw in ('','null'):
            x += '6'
        else:
            v = float(raw)
            if not math.isfinite(v):
                raise ValueError('invalid measurement')
            x += str(bisect_right(edges,v))
    return x


def get(table):
    url = URL+','.join(FIELDS)+'+from+'+table+'&format=csv'
    raw = subprocess.check_output(['curl','-q','-fsSL','--max-time','40',
                                   '--max-filesize','1800000',url])
    reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))
    if reader.fieldnames != FIELDS:
        raise ValueError('unexpected fields')
    data = {}
    for row in reader:
        key = int(row['kepid']),row['kepoi_name']
        if key in data or not key[1]:
            raise ValueError('invalid KOI key')
        data[key] = row
    return data


def build(dev):
    old = get('q1_q16_koi')
    middle = get('q1_q17_dr24_koi')
    later = {} if dev else get('q1_q17_dr25_koi')
    data = {'train':Counter(),'dev':[[] for _ in range(20)]}
    if not dev:
        data['test'] = [[] for _ in range(20)]
    omitted = Counter()
    for split in data:
        first,last = (middle,later) if split=='test' else (old,middle)
        for key in sorted(first):
            star = key[0]
            if which(star)!=split:
                continue
            row = first[key]
            if row['koi_pdisposition'] not in LABELS:
                omitted[split]+=1
                continue
            x = features(row)
            successor = last.get(key,{}).get('koi_pdisposition')
            y = '?' if successor not in LABELS else str(int(row['koi_pdisposition']!=successor))
            if split=='train':
                data[split][x+y] += 1
            else:
                data[split][star//5%20].append(x+y)
        if split!='train':
            rng = random.Random(617)
            for group in data[split]:
                rng.shuffle(group)
    data['ineligible'] = omitted
    return data


if __name__=='__main__':
    print(json.dumps(build('--dev' in sys.argv),sort_keys=True,separators=(',',':')))
