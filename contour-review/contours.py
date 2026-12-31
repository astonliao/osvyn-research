"""Rasterize simple closed contours into horizontal runs, never loading the photographs."""
import math
import collections


def mask(points):
    edges = collections.defaultdict(list)
    if not points:
        return {}
    if len(points)<3 or not all(math.isfinite(x) and math.isfinite(y) and
                               0<=x<=2576 and 0<=y<=1934 for x,y in points):
        raise ValueError('invalid contour')
    for (a,b),(c,d) in zip(points,points[1:]+points[:1]):
        if b>d:
            a,b,c,d=c,d,a,b
        for y in range(math.ceil(b-.5),math.ceil(d-.5)):
            edges[y].append(math.ceil(a+(y+.5-b)*(c-a)/(d-b)-.5))
    spans = {}
    for y,xs in edges.items():
        xs.sort()
        if len(xs)%2:
            raise ValueError('unpaired edge')
        spans[y]=[(l,r) for l,r in zip(xs[::2],xs[1::2]) if r>l]
    return spans


def area(m):
    return sum(j-i for row in m.values() for i,j in row)


def dice(a,b):
    denom = area(a)+area(b)
    tp = sum(max(0,min(r,j)-max(l,i)) for y in a.keys()&b.keys()
             for l,r in a[y] for i,j in b[y])
    return 2*tp/denom if denom else 1.


def gap(cup1,disc1,cup2,disc2):
    def height(shape):
        if not shape:
            raise ValueError('missing contour')
        values = [y for _,y in shape]
        h = max(values)-min(values)
        if h<=0:
            raise ValueError('zero extent')
        return h
    return abs(height(cup1)/height(disc1)-height(cup2)/height(disc2))
