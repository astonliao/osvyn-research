import unittest
import numpy as np
from sampling import Grid,trilinear,scalar
from test_sampling import HEADER


def grid(s):
    return Grid(HEADER.replace(b'-1 0 0 0 1 0 0 0 -1',s),'case.raw')


class Direction(unittest.TestCase):
    def test_header_roundoff(self):
        # Exact direction field in the header that stopped the first pass.
        a = grid(b'1 0 0 0 1 0 0 0 0.99999999999999989')
        self.assertNotEqual(a.scale[-1],2.)
        np.testing.assert_allclose(a.locate(np.array([12.,-6.,11.])),[0,0,5],atol=1e-12)

    def test_rotated_metaio(self):
        a = grid(b'0 1 0 -1 0 0 0 0 1')
        w = np.array([12.-.9*3.25,-6.+.75*2.50,1.+2.*6.75])
        np.testing.assert_allclose(a.locate(w),[2.5,3.25,6.75])
        z,y,x = np.indices((21,58,50))
        values = z*10+y*2+x
        for v in (scalar(values,a,w),trilinear(values,a.locate(w)[None])[0][0]):
            self.assertAlmostEqual(v,76.5)

    def test_malformed(self):
        for v in (b'1 0 0 0 0 0 0 0 1',b'1 0 0 0 1 0 0 0 .999',b'nan 0 0 0 1 0 0 0 1'):
            with self.assertRaises(ValueError):
                grid(v)
