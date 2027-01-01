import math,struct,zlib
import unittest
from types import SimpleNamespace
from io import BytesIO
import numpy as np
from sampling import Grid,scalar,trilinear,sample,ARMS,directions
from scans import read


HEADER = b"""ElementDataFile = case.raw
NDims = 3
BinaryData = True
ElementType = MET_SHORT
Offset = 12 -6 1
TransformMatrix = -1 0 0 0 1 0 0 0 -1
ElementSpacing = .75 .9 2
DimSize = 50 58 21
"""


class Sampling(unittest.TestCase):
    def setUp(self):
        self.grid = Grid(HEADER,'case.raw')
        self.raw = np.arange(50*58*21,dtype='i2').reshape(21,58,50)%1400-910

    def test_direction(self):
        y = self.grid.locate(np.array([[9.,-4.2,-11.]]))
        np.testing.assert_allclose(y,[[4,2,6]])
        self.assertEqual(scalar(self.raw,self.grid,[9,-4.2,-11]),float(self.raw[6,2,4]))

    def test_scalar(self):
        q = np.random.default_rng(41).uniform([-27,-8,-42],[14,48,2],size=(100,3))
        v,_ = trilinear(self.raw,self.grid.locate(q))
        np.testing.assert_allclose(v,[scalar(self.raw,self.grid,p) for p in q],atol=1e-9)

    def test_padding(self):
        y,m = trilinear(self.raw,np.array([[-1.,0.,0.],[0.,0.,0.],[49.,57.,20.]]))
        self.assertEqual(m.tolist(),[True,False,False])
        self.assertEqual(y.tolist(),[-1000.,float(self.raw[0,0,0]),float(self.raw[-1,-1,-1])])

    def test_constant(self):
        for arm in ARMS:
            b,pads,off = sample(self.raw*0-400,self.grid,np.array([[-6.,18.,-19.]]),arm)
            self.assertEqual((pads,off),(0,0))
            self.assertEqual(b[0].tolist(),[100]+[100,0,100,100,100,0]*6)
            d = directions(arm).reshape(-1,3)
            self.assertEqual(len(np.unique(d.round(12),axis=0)),24)

    def test_reject(self):
        for old,new in [(b'case.raw',b'other.raw'),(b'MET_SHORT',b'MET_CHAR'),(b'-1 0 0',b'0 1 0')]:
            with self.assertRaises(ValueError):
                Grid(HEADER.replace(old,new),'case.raw')

    def test_stream(self):
        data = b'a'*3_500_000
        packed = zlib.compress(data)[2:-4]
        crc = zlib.crc32(data)
        info = SimpleNamespace(header_offset=0,filename='abc',file_size=len(data),CRC=crc,compress_size=len(packed))
        raw = b'PK\x03\x04'+struct.pack('<HHHHHIIIHH',20,0,8,0,0,crc,len(packed),len(data),3,0)+b'abc'+packed
        dest = bytearray(len(data))
        read(SimpleNamespace(take=BytesIO(raw).read,pos=0),info,dest)
        self.assertEqual(dest,data)
        with self.assertRaises(ValueError):
            read(SimpleNamespace(take=BytesIO(raw[:-1]).read,pos=0),info,dest)
