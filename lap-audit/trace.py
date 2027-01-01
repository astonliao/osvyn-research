"""Scalar midpoint replay without using the simulator's vector, quaternion or crossing routines."""
from math import sqrt
import subprocess
from pathlib import Path
from archive import check
import courses


def norm(seq):
    return sqrt(sum(x*x for x in seq))


def slope(v,cmd,e):
    vx,vy,vz,q,a,b,c,x,y,z,u = v[3:]
    kt,kw,d = e[3:]
    target = [(cmd[i+1]-v[i+10])/kw*j for i,j in enumerate([.01,.011,.018])]
    f = min(1,1.6/max(1.e-14,norm(target)))
    return (vx,vy,vz, 2*(a*c+q*b)*u+d*(e[0]-vx),
            2*(b*c-q*a)*u+d*(e[1]-vy),
            (1-2*(a*a+b*b))*u-9.81+d*(e[2]-vz),
            -(a*x+b*y+c*z)/2,(q*x+b*z-c*y)/2,(q*y+c*x-a*z)/2,(q*z+a*y-b*x)/2,
            (target[0]*f-.007*y*z)/.01,(target[1]*f+.008*x*z)/.011,
            (target[2]*f-.001*x*y)/.018,(cmd[0]-u)/kt)


def move(v,delta,h):
    z = [a+h*b for a,b in zip(v,delta)]
    q = norm(z[6:10])
    z[6:10] = [x/q for x in z[6:10]]
    return z


def event(a,b,g):
    x,y,z,u,v,_ = g
    d = [u*(p[0]-x)+v*(p[1]-y) for p in (a,b)]
    if not d[0]<0<=d[1]:
        return -1,False
    w = (d[1]/(d[1]-d[0]),d[0]/(d[0]-d[1]))
    px,py,pz = [x0*w[0]+x1*w[1] for x0,x1 in zip(a[:3],b[:3])]
    return w[1],max(abs(pz-z),abs(u*(py-y)-v*(px-x)))<.625


def replay(executable,folder,seed,arm,layout,rep,sub,expected=None):
    gates = courses.read(folder/'courses.txt')[layout][1]
    command = [str(executable.resolve()),'trace',str(folder),str(seed),str(arm),str(layout),str(rep),str(sub)]
    text = subprocess.check_output(command,text=True,timeout=90)
    first,*middle,last = text.splitlines()
    check(last.startswith('end ') and middle)
    if expected is not None:
        check(last[4:]==expected,'changed race on replay')
    result = list(map(float,last[4:].split()))
    e = list(map(float,first.split()))
    error = 0.
    previous = None
    times = []
    outside = False
    floor = False
    for i,row in enumerate(middle):
        values = list(map(float,row.split()))
        t,h = values[:2]
        v = values[2:16]
        cmd = values[16:20]
        actual = values[20:]
        check(len(actual)==14 and abs(t-i*h)<1e-10 and h==.02/sub)
        check(previous is None or previous==v)
        mid = move(v,slope(v,cmd,e),h/2)
        y = move(v,slope(mid,cmd,e),h)
        error = max(error,max(abs(j-k) for j,k in zip(y,actual)))
        check(error<1e-10 and abs(norm(y[6:10])-1)<1e-11)
        check(1<=cmd[0]<=25 and norm(cmd[1:])<=7.000001)
        point,inside = event(v,actual,gates[(len(times)+1)%7])
        floor = actual[2]<=0
        if point>=0 and not floor:
            if inside:
                times.append(t+point*h)
            else:
                outside = True
        previous = actual
    check(len(times)==result[6] and all(abs(t-stamp)<1.e-10 for t,stamp in zip(times,result[11:18])))
    check(outside==(result[5]==2) and floor==(result[5]==3) and (len(times)==7)==(result[5]==1))
    check((len(middle)+sub-1)//sub==result[7])
    return dict(seed=seed,arm=arm,layout=layout,rep=rep,substeps=sub,
                steps=len(middle),events=len(times),max_error=error)
