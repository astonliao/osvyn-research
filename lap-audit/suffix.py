"""A conservative time interval for one unfinished simulator record."""
from argparse import ArgumentParser
from math import hypot,isfinite,sqrt
import json
from pathlib import Path


def dot(u,v):
    return sum(x*y for x,y in zip(u,v,strict=True))


def reach(t,pos,vel,gate):
    """Seconds from start, xyz position and velocity, gate xyz and unit horizontal normal."""
    if not (len(pos)==len(vel)==3 and len(gate)==6 and
            all(type(x) in (int,float) and isfinite(x) and abs(x)<1e4 for x in [t,*pos,*vel,*gate])
            and 0<=t<=24 and hypot(*vel)<=50 and gate[-1]==0 and
            abs(hypot(*gate[3:])-1)<1.e-9):
        raise ValueError('outside model envelope')
    u,v = gate[3:5]
    scale = hypot(u,v)
    across = (-v/scale,u/scale,0.)
    relative = [a-b for a,b in zip(pos,gate)]
    clip = lambda x:max(-.625,min(.625,x))
    offset = clip(dot(relative,across))
    travel = [offset*across[0]-relative[0],offset*across[1]-relative[1],
              clip(relative[2])-relative[2]]
    d = hypot(*travel)
    acc,max_step = 46.,.005
    distance = d-acc*max_step**2/8-1.e-8
    if distance<=0:
        return t,24.
    speed = dot(travel,vel)/d
    dt = (sqrt(speed**2+2*acc*distance)-speed)/acc
    return min(24.,t+max(0.,dt-1.e-9)),24.


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('sample',type=Path)
    x = json.loads(p.parse_args().sample.read_text())
    lo,hi = reach(x['t'],x['pos'],x['vel'],x['gate'])
    print(json.dumps(dict(earliest_score=lo,latest_score=hi,finish_confirmed=False)))
