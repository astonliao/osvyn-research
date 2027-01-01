"""Fixed-cost, calibrated world-space CT comparisons on deidentified research data."""
import itertools
import math
import numpy as np
from intake import check

RADII = (1.5,2.5,4.,6.,9.,13.)
ARMS = ('axial','multiview','sphere')


def directions(mode):
    d = []
    if mode=='sphere':
        for i in range(12):
            z = (i+.5)/12
            r = math.sqrt(1.-z*z)
            t = i*math.pi*(3-math.sqrt(5))
            d.append([r*math.cos(t),r*math.sin(t),z])
    elif mode in ARMS:
        n = 12 if mode=='axial' else 4
        for axis in ([2] if n==12 else [2,1,0]):
            for i in range(n):
                a = math.pi*(i+.5)/n
                v = [math.cos(a),math.sin(a)]
                v.insert(axis,0.)
                d.append(v)
    a = np.asarray(d)
    check(a.shape==(12,3) and np.allclose((a*a).sum(axis=1),1))
    return np.stack([a,-a],axis=1)


class Grid:
    def __init__(self,meta,expected):
        pairs = [line.split('=',1) for line in meta.decode('ascii').splitlines() if line.strip()]
        attrs = {k.strip():v.strip() for k,v in pairs}
        check(len(pairs)==len(attrs))
        check(attrs['ElementDataFile']==expected and attrs['ElementType']=='MET_SHORT' and
              attrs['NDims']=='3' and attrs['BinaryData']=='True' and
              attrs.get('BinaryDataByteOrderMSB','False')=='False' and
              attrs.get('ElementByteOrderMSB','False')=='False' and
              attrs.get('CompressedData','False')=='False' and int(attrs.get('HeaderSize','0'))==0)
        self.shape = tuple(int(i) for i in attrs['DimSize'].split())
        check(len(self.shape)==3 and all(1<i<=1250 for i in self.shape))
        vector = lambda k:np.array(list(map(float,attrs[k].split())))
        self.spacing = vector('ElementSpacing')
        self.origin = vector('Offset')
        axes = vector('TransformMatrix').reshape(3,3).T
        check(self.spacing.shape==self.origin.shape==(3,) and np.all(np.isfinite(self.origin)))
        check(np.all((self.spacing>0)&(self.spacing<=5.)))
        # MetaIO stores basis vectors in columns. Preserve the serialized coefficients.
        check(np.isfinite(axes).all() and
              np.max(np.abs(axes.T.dot(axes)-np.eye(3)))<1.e-5,'invalid direction cosines')
        self.axes = axes
        self.signs = np.sign(axes.diagonal())
        self.diagonal = np.array_equal(np.diag(axes.diagonal()),axes)
        self.scale = self.spacing*axes.diagonal()
        self.inverse = np.linalg.inv(axes)
        self.bytes = math.prod(self.shape)*2

    def locate(self,xyz):
        if self.diagonal:
            p = (xyz-self.origin)/self.scale
            physical = self.origin+p*self.scale
        else:
            p = np.einsum('ij,...j->...i',self.inverse,xyz-self.origin)/self.spacing
            physical = self.origin+np.einsum('ij,...j->...i',self.axes,p*self.spacing)
        check(np.all(np.isfinite(p)) and np.max(np.abs(physical-xyz))<1e-8)
        return p


def trilinear(raw,points):
    """Gather a small batch only. Grid locations are xyz, storage order is zyx."""
    lo = np.floor(points).astype(np.int32)
    frac = points-lo
    within = (points>=0).all(axis=-1)&(points<=np.array(raw.shape[::-1])-1).all(axis=-1)
    lo = np.clip(lo,0,np.array(raw.shape[::-1],dtype=np.int32)-1)
    out = np.zeros(points.shape[:-1])
    for delta in itertools.product([0,1],repeat=3):
        index = tuple(np.minimum(lo[...,axis]+delta[axis],raw.shape[2-axis]-1) for axis in (2,1,0))
        weight = np.where(np.array(delta),frac,1-frac).prod(axis=-1)
        out += raw[index]*weight
    out[~within] = -1000.
    return np.clip(out,-1000.,530.),~within


def scalar(raw,grid,xyz):
    if grid.diagonal:
        v = [(x-float(b))/float(a) for x,b,a in zip(xyz,grid.origin,grid.scale)]
    else:
        v = np.linalg.solve(grid.axes*grid.spacing[None,:],np.asarray(xyz)-grid.origin)
    if any(x<0 or x>n-1 for x,n in zip(v,grid.shape)):
        return -1000.
    pairs = []
    for x,n in zip(v,grid.shape):
        a = math.floor(x)
        pairs.append([(a,1-(x-a)),(min(a+1,n-1),x-a)])
    val = sum(u*v*w*int(raw[k,j,i]) for (i,u),(j,v),(k,w) in itertools.product(*pairs))
    return min(530.,max(-1000.,val))


def sample(raw,grid,xyz,mode):
    check(raw.shape==grid.shape[::-1] and xyz.ndim==2 and xyz.shape[1]==3 and len(xyz)>0)
    offset = np.asarray(RADII)[:,None,None,None]*directions(mode)
    points = np.concatenate([np.zeros((1,3)),offset.reshape(-1,3)])
    result = []
    count,off = 0,0
    for begin in range(0,len(xyz),128):
        coords = xyz[begin:begin+128,None,:]+points
        row,padded = trilinear(raw,grid.locate(coords))
        count += int(padded.sum())
        off += int(padded[:,0].sum())
        if begin==0:
            alternate = [scalar(raw,grid,p) for p in coords[0]]
            check(np.max(np.abs(row[0]-alternate))<1.e-8,'scalar sample disagreement')
        values = row[:,1:].reshape(-1,len(RADII),12,2)
        v = values.reshape(-1,len(RADII),24)
        angular = np.abs(values[...,0]-values[...,1])
        block = np.stack([v.mean(axis=2)+1000,v.std(axis=2),v.max(axis=2)+1000,v.min(axis=2)+1000,
                          values.min(axis=3).max(axis=2)+1000,angular.mean(axis=2)],axis=2)
        features = np.column_stack([row[:,0]+1000,block.reshape(len(row),-1)])
        check(np.isfinite(features).all() and features.shape[1]==37)
        result.append(np.clip(np.rint(features/6),0,255).astype('u1'))
    return np.vstack(result),count,off
