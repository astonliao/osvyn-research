"""Use public identifiers only. The split and permission changes in the experiment are constructed."""
import csv
import hashlib
import io
from pathlib import Path
import subprocess
from urllib.parse import urlencode

QUERY = ("select kepid,tce_plnt_num,tce_period,av_training_set from q1_q17_dr24_tce "
         "where av_training_set in ('AFP','NTP','PC')")
LINK = 'https://exoplanetarchive.ipac.caltech.edu/TAP/sync?'+urlencode(dict(query=QUERY,format='csv'))
OSVYN = 'https://osvyn.net/edition/solutions/files/evaluation-split.csv'
SOURCES = {
    'events.csv': (LINK, 'c560b1765a53f353c3cc634fce3c071947481e09e8c61258b0ad8002438056e8'),
    'split.csv': (OSVYN, 'd161f42e97e2a2974babc84d507faf609767acc314eced37d798565e5996e761'),
}


def get(folder, name):
    folder.mkdir(exist_ok=True, parents=True)
    link, sha = SOURCES[name]
    dest = folder/name
    raw = dest.read_bytes() if dest.exists() else subprocess.check_output(
        ['curl','-qfsSL','--proto','=https','--retry','2','--max-time','60',
         '--max-filesize','2000000',link])
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError('Source bytes differ. Check publication and row order before running.')
    if not dest.exists():
        dest.write_bytes(raw)
    return dest


def groups(folder):
    hosts = {}
    with get(folder,'events.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            star, event = int(row['kepid']), int(row['tce_plnt_num'])
            ids = hosts.setdefault(star, set())
            if event in ids:
                raise ValueError('Duplicate observation')
            ids.add(event)
    if len(hosts) != 9865 or sum(map(len,hosts.values())) != 15737:
        raise ValueError('Unexpected observation coverage')
    return {k:sorted(v) for k,v in sorted(hosts.items())}
