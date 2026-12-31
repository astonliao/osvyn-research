"""Optional external provenance check, separate from the frozen evaluation."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
from urllib.parse import urlencode

import data

QUERY = ("select kepid,tce_plnt_num,tce_period,av_training_set from q1_q17_dr24_tce "
         "where av_training_set in ('AFP','NTP','PC')")


def download():
    url = 'https://exoplanetarchive.ipac.caltech.edu/TAP/sync?'+urlencode(dict(query=QUERY,format='csv'))
    return subprocess.check_output(['curl','-qfsSL','--retry','1','--max-time','60',
                                    '--max-filesize','2000000','--proto','=https',url])


def compare(raw,cache):
    other = {}
    for row in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))):
        k = (int(row['kepid']),int(row['tce_plnt_num']))
        if k in other:
            raise ValueError('Duplicate archive key')
        t = float(row['tce_period'])
        if not math.isfinite(t) or t<=0:
            raise ValueError('Invalid period')
        other[k] = row['av_training_set'],t
    missing,changed,period_changed,n = 0,0,0,0
    for split in ['train','val','test']:
        for k,label,_,_,period in data.read(cache,split):
            n += 1
            if k not in other:
                missing += 1
                continue
            tag,reference = other.pop(k)
            changed += tag!=label
            period_changed += not math.isclose(period,reference,rel_tol=1e-5,abs_tol=1e-5)
    return dict(sha256=hashlib.sha256(raw).hexdigest(),events=n,missing=missing,
                surplus=len(other),labels_changed=changed,periods_changed=period_changed)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True,parents=True)
    result = compare(download(),args.cache)
    print(json.dumps(result,indent=2))
    if result['events']!=15737 or any(result[k] for k in ['missing','surplus','labels_changed','periods_changed']):
        raise SystemExit('Source discrepancy. Investigate versions before combining.')
