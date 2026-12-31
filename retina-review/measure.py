"""Pixel-center geometry and grouping. Never read clinical labels or pair related people across splits."""
from collections import defaultdict
from pathlib import Path
import json
import math
import numpy as np
from PIL import Image

H,W = 242,322
ARMS = ('fit','development','test')
COUNTS = {'fit':146,'development':47,'test':51}


def group(code):
    return ('fit','fit','fit','development','test')[int(code[3:6])%5]


def ids(root, arm):
    keys = sorted(k[:-4] for k in json.loads((root/'progress.json').read_text())
                  if k.endswith('.raw') and group(k)==arm)
    if len(keys)!=2*COUNTS[arm] or any(a[:-2]!=b[:-2] or (a[-2:],b[-2:])!=('OD','OS')
                                      for a,b in zip(keys[::2],keys[1::2])):
        raise ValueError('Incomplete or mixed eye pair')
    return keys


def image(path):
    with Image.open(path) as im:
        if im.size!=(W,H) or im.mode!='RGB':
            raise ValueError('Invalid scaled data')
        return np.array(im)


def polygon(vertices):
    """Half-open even-odd crossing rule on centers (8*x+4,8*y+4) of the original field."""
    if len(vertices)<3:
        raise ValueError('Insufficient vertices')
    mask = np.zeros((H,W),bool)
    x = 8*np.arange(W)+4
    for row in range(H):
        y = row*8+4
        cross = sorted(x1+(y-y1)*(x2-x1)/(y2-y1)
                       for (x1,y1),(x2,y2) in zip(vertices,vertices[1:]+vertices[:1])
                       if (y1<=y<y2) or (y2<=y<y1))
        if len(cross)%2:
            raise ValueError('Unpaired edge')
        for lo,hi in zip(cross[::2],cross[1::2]):
            mask[row] |= (lo<=x)&(x<hi)
    return mask


def references(root,key):
    def mask(name):
        text = (root/name).read_bytes().decode('utf-8-sig')
        points = [tuple(map(float,s.replace(',',' ').split())) for s in text.splitlines() if s.strip()]
        return polygon(points)
    return np.array([[mask(key+'.'+t+r) for t in ('disc','cup')] for r in ('1','2')])


def dice(a,b):
    total = int(np.count_nonzero(a))+int(np.count_nonzero(b))
    return 2*int(np.count_nonzero(a&b))/total if total else 1.


def ratio(pair):
    heights = []
    for m in pair:
        y = np.flatnonzero(m.any(axis=1))
        if not len(y):
            return None
        heights.append(int(y[-1]-y[0]+1))
    return heights[1]/heights[0]


def delta(a,b):
    return min(abs(a-b),1.) if a is not None and b is not None else 1.


def interior(m, size=1):
    out = m.copy()
    for _ in range(size):
        t = np.pad(out,1)
        out &= t[:-2,1:-1]&t[2:,1:-1]&t[1:-1,:-2]&t[1:-1,2:]
    return out


def rim(mask, size=1):
    return (~interior(~mask,size))&(~interior(mask,size))&interior(np.ones_like(mask),size)
