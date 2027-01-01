"""Generate all layouts without touching trajectory outcomes."""
import ast
from hashlib import sha256
import json
from math import atan2,cos,dist,pi,sin
from pathlib import Path
from random import Random
import re
from archive import Trials,check


def reference(trials):
    text = trials.document('track.yaml')
    poses = re.findall(r'position: (\[[^\]]+\])\s+rotation: (\[[^\]]+\])',text)
    check(len(poses)==7)
    result = []
    for a,b in poses:
        p = ast.literal_eval(a)
        w,u,v,z = ast.literal_eval(b)
        check(u==v==0 and abs(w*w+z*z-1)<2e-6)
        theta = 2*atan2(z,w)
        result.append([*p,cos(theta),sin(theta),0.])
    return result


def layout(family,key):
    r = Random(97317+key*1361)
    phase = r.random()*2*pi
    rot = r.random()*2*pi
    radius = r.uniform(6,8)
    aspect = r.uniform(.73,1.15)
    height = r.uniform(.4,1.25)
    if family=='long':
        radius,aspect = r.uniform(8,10),r.uniform(.35,.50)
    if family=='high':
        height = r.uniform(2.,2.7)
    def pos(t):
        a = radius*(1+.055*cos(3*t+phase))
        x,y = a*cos(t),a*aspect*sin(t)
        if family=='eight':
            y = a*.69*sin(2*t)
        return (x*cos(rot)-y*sin(rot),y*cos(rot)+x*sin(rot),3.6+height*sin(2*t+phase))
    result = []
    for i in range(7):
        t = phase+2*pi*i/7
        x0,y0,_ = pos(t-.001)
        x1,y1,_ = pos(t+.001)
        yaw = atan2(y1-y0,x1-x0)+r.uniform(-.06,.06)
        result.append([*pos(t),cos(yaw),sin(yaw),0.])
    return result


def make(cache,folder):
    courses = [('source',0,reference(Trials(cache)))]
    for name,offset,n in [('fit',100,24),('development',200,12),('long',300,16),
                          ('eight',400,16),('high',500,16)]:
        courses.extend((name,k,layout(name,k)) for k in range(offset,offset+n))
    signatures = set()
    positions = set()
    for family,key,track in courses:
        d = tuple(sorted(round(dist(a[:3],b[:3]),7) for i,a in enumerate(track) for b in track[:i]))
        check(d[0]>.25 and d not in signatures,'repeated or degenerate course')
        signatures.add(d)
        for p in track:
            pose = tuple(round(x,8) for x in p)
            check(pose not in positions)
            positions.add(pose)
    out = ''.join(f'{name} {k} '+' '.join(f'{v:.14g}' for row in track for v in row)+'\n'
                  for name,k,track in courses)
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'courses.txt').write_text(out)
    return dict(courses=len(courses),poses=len(positions),signatures=len(signatures),
                digest=sha256(out.encode()).hexdigest())


def read(file):
    out = {}
    for line in file.read_text().splitlines():
        family,key,*values = line.split()
        check(len(values)==42)
        out[int(key)] = (family,[list(map(float,values[k:k+6])) for k in range(0,42,6)])
    return out


if __name__=='__main__':
    import sys
    print(json.dumps(make(Path(sys.argv[1]),Path(sys.argv[2])),sort_keys=True))
