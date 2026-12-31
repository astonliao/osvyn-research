"""Read bounded little-endian NumPy arrays. Never deserialize objects or upstream model code."""
import ast
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import struct
import subprocess
import time
import math

ROOT = Path(__file__).resolve().parent
BASE = 'https://huggingface.co/datasets/appleparan/telemanom/resolve/2d22e1061be83a88b7b9e48df35163d5147adc9d/'
LABELS = 'https://raw.githubusercontent.com/khundman/telemanom/2e6c5b6c3558e7835601519b7bdef37c649bdbdc/labeled_anomalies.csv'
LABEL_SHA = '057ce2d6c8875982bf4e5404aefea14efdcbce413d80826d2b737c95b59b7539'
FOLDERS = ('train','test','2018-05-19_15.00.10/y_hat')


def sha(b):
    return hashlib.sha256(b).hexdigest()


def get(link):
    return subprocess.check_output(['curl','-qfsSL','--retry','2','--max-time','45','--proto','=https',
                                    '--max-filesize','18000000','--limit-rate','2000k',link])


def catalog(raw):
    if sha(raw)!=LABEL_SHA:
        raise ValueError('Reference catalog drift')
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    counts = Counter(r['chan_id'] for r in rows)
    if {k for k,n in counts.items() if n!=1}!={'P-2'}:
        raise ValueError('Unexpected duplicate inventory')
    result = {}
    for row in rows:
        name = row['chan_id']
        if name=='P-2':
            continue
        if not re.fullmatch('[A-Z]-[0-9]+',name):
            raise ValueError('Invalid channel')
        length = int(row['num_values'])
        events = sorted(tuple(x) for x in ast.literal_eval(row['anomaly_sequences']))
        if not all(0<=a<=b<length for a,b in events):
            raise ValueError('Invalid event')
        if any(a<=previous for (_,previous),(a,_) in zip(events,events[1:])):
            raise ValueError('Overlapping event definitions')
        result[name] = row['spacecraft'],length,events
    if Counter(v[0] for v in result.values())!={'MSL':27,'SMAP':53}:
        raise ValueError('Channel mismatch')
    return result


def read_array(b,width):
    if b[:8]!=b'\x93NUMPY\x01\x00':
        raise ValueError('Expected NPY v1')
    offset = 10+struct.unpack_from('<H',b,8)[0]
    if offset>1024 or offset>len(b):
        raise ValueError('Unexpected header')
    header = ast.literal_eval(b[10:offset].decode('ascii').strip())
    shape = header['shape']
    if header['descr'] not in ('<f8','<f4') or header['fortran_order'] or not isinstance(shape,tuple):
        raise ValueError('Non-numeric, non-C or unsupported dtype')
    if not shape or type(shape[0]) is not int or not 1<=shape[0]<=50000:
        raise ValueError('Invalid length')
    if shape[1:]!=((width,) if width!=1 else ()):
        raise ValueError('Column mismatch')
    scalar = struct.Struct('<d' if header['descr']=='<f8' else '<f')
    stride = scalar.size*width
    if len(b)!=offset+shape[0]*stride:
        raise ValueError('Payload size mismatch')
    vals = [scalar.unpack_from(b,i)[0] for i in range(offset,len(b),stride)]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError('Non-finite telemetry')
    return vals


def source(name,mission,length):
    arrays,hashes = [],[]
    for folder in FOLDERS:
        b = get(BASE+'data/data/'+folder+'/'+name+'.npy')
        hashes.append(sha(b))
        width = 1 if folder==FOLDERS[-1] else (25 if mission=='SMAP' else 55)
        arrays.append(read_array(b,width))
    if len(arrays[1])!=length or len(arrays[2])!=length-260:
        raise ValueError('Invalid stream alignment')
    return arrays,hashes


def pack(arrays):
    return b''.join(struct.pack('<I'+str(len(a))+'d',len(a),*a) for a in arrays)


def unpack(b):
    p = 0
    arrays = []
    for _ in range(3):
        n, = struct.unpack_from('<I',b,p)
        if n<1 or n>50000:
            raise ValueError('Invalid cached shape')
        p += 4
        arrays.append(struct.unpack_from('<'+str(n)+'d',b,p))
        p += 8*n
    if p!=len(b):
        raise ValueError('Cache tail')
    return arrays


def stream(cache,name,mission,length,lock):
    path = cache/(name+'.bin')
    if not path.exists():
        values,hashes = source(name,mission,length)
        if hashes!=lock[name]['files']:
            raise ValueError('Source drift: '+name)
        buf = pack(values)
        if sha(buf)!=lock[name]['series']:
            raise ValueError('Transformation drift')
        path.write_bytes(buf)
    buf = path.read_bytes()
    if sha(buf)!=lock[name]['series']:
        raise ValueError('Corrupt cache')
    return unpack(buf)
