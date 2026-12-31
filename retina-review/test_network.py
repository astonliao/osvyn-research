"""Synthetic gradient, geometry, training determinism and saved-weight checks."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
import measure
import segment


class Network(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        segment.setup()

    def test_network_and_serialization(self):
        rng = np.random.default_rng(13)
        x = rng.integers(256,size=(2,242,322,3),dtype='uint8')
        z = segment.reduce_rgb(x)
        self.assertEqual(tuple(z.shape),(2,3,128,168))
        y = torch.zeros((2,2,128,168))
        y[:,0,30:90,35:95] = 1
        y[:,1,44:68,48:72] = 1
        a,u = segment.fit(z,y,41,epochs=1)
        b,v = segment.fit(z,y,41,epochs=1)
        self.assertEqual(u,v)
        self.assertTrue(np.isfinite(u).all())
        self.assertTrue(all(torch.isfinite(w.grad).all() for w in a.parameters()))
        p = segment.predict(a,x)
        self.assertEqual(p.shape,(2,2,measure.H,measure.W))
        self.assertTrue(((0<=p)&(p<=1)).all())
        np.testing.assert_array_equal(p,segment.predict(b,x))
        with tempfile.TemporaryDirectory() as d:
            file = Path(d,'m.npz')
            segment.save(a,file)
            restored = segment.load(file)
            np.testing.assert_array_equal(p,segment.predict(restored,x))

    def test_correct_output_preferred(self):
        y = torch.zeros((2,2,16,16))
        y[:,:,6:9,5:12] = 1
        correct = 15*(2*y-1)
        self.assertLess(segment.objective(correct,y).item(),.001)
        self.assertGreater(segment.objective(-correct,y).item(),1.)

    def test_constant_image(self):
        x = np.zeros((1,242,322,3),np.uint8)
        self.assertEqual(float(segment.reduce_rgb(x).abs().max()),0.)


if __name__=='__main__':
    unittest.main(verbosity=2)
