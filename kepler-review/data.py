"""Read only the fields used by this study from the original AstroNet TFRecords."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parent
LABELS = ('NTP', 'AFP', 'PC')
MIRRORS = ('https://drive.usercontent.google.com/download?export=download&id=',
           'https://drive.google.com/uc?export=download&id=')


def fetch(folder, name, spec):
    """Pin the complete frame stream before parsing. Never execute downloaded code."""
    path = Path(folder, name)
    if path.exists():
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != spec['sha256']:
            raise ValueError('Cached file differs from source lock: '+name)
        return raw
    for prefix in MIRRORS:
        res = subprocess.run(['curl', '-qfsSL', '--max-time', '90', '--retry', '1',
                              '--max-filesize', '25000000', '--proto', '=https',
                              prefix + spec['id']], capture_output=True)
        if res.returncode == 0 and sha256(res.stdout).hexdigest() == spec['sha256']:
            path.write_bytes(res.stdout)
            return res.stdout
    raise ValueError('Source unavailable or changed: '+name)


def varint(b, p=0):
    n = 0
    for shift in range(0, 64, 7):
        if p == len(b):
            break
        v = b[p]
        p += 1
        n |= (v & 127) << shift
        if v < 128:
            return n, p
    raise ValueError('Invalid varint')


def fields(b):
    """Only length-delimited fields occur outside the packed numeric values."""
    p = 0
    while p < len(b):
        tag, p = varint(b, p)
        size, p = varint(b, p)
        if tag % 8 != 2 or tag < 8 or p+size > len(b):
            raise ValueError('Invalid message')
        yield tag >> 3, b[p:p+size]
        p += size


def one(b, expected):
    (tag, value), = fields(b)
    if tag != expected:
        raise ValueError('Wrong field type')
    return value


def decode(b, ids_only=False):
    values = {}
    for tag, entry in fields(one(b, 1)):
        (a, key), (c, value) = fields(entry)
        name = key.decode('ascii')
        if tag != 1 or (a, c) != (1, 2) or name in values:
            raise ValueError('Malformed Example')
        if name in ('kepid', 'tce_plnt_num'):
            buf = one(one(value, 3), 1)
            num, p = varint(buf)
            if p != len(buf) or not 0 < num < 2**31:
                raise ValueError('Invalid ID')
            values[name] = num
        elif ids_only:
            continue
        elif name in ('global_view', 'local_view','tce_period'):
            v = np.frombuffer(one(one(value, 2), 1), dtype='<f4')
            size = dict(global_view=2001, local_view=201, tce_period=1)[name]
            if len(v) != size or not np.isfinite(v).all():
                raise ValueError('Invalid signal')
            values[name] = v
        elif name == 'av_training_set':
            values[name] = one(one(value, 1), 1).decode('ascii')
    k = (values['kepid'], values['tce_plnt_num'])
    if ids_only:
        return k
    label = values['av_training_set']
    if label not in LABELS + ('UNK',):
        raise ValueError('Unrecognized label')
    return k, label, values['global_view'], values['local_view'], float(values['tce_period'][0])


def records(raw, ids_only=False):
    p = 0
    while p < len(raw):
        if len(raw)-p < 16:
            raise ValueError('Truncated header')
        n, = struct.unpack_from('<Q', raw, p)
        if n < 1 or n > 64000 or p+n+16 > len(raw):
            raise ValueError('Invalid record size')
        # File SHA-256 in fetch authenticates the exact frame bytes, including CRCs.
        yield decode(raw[p+12:p+12+n], ids_only)
        p += n+16
    if p == 0:
        raise ValueError('No records')


def read(folder, split, ids_only=False):
    lock = json.loads((ROOT / 'sources.json').read_text())
    files = [k for k in sorted(lock) if k.startswith(split+'-')]
    if len(files) != (8 if split == 'train' else 1):
        raise ValueError('Wrong shard set')
    for name in files:
        yield from records(fetch(folder, name, lock[name]), ids_only)
