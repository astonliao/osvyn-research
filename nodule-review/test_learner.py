import tempfile
import unittest
from pathlib import Path
import subprocess
import numpy as np
from learner import fit,apply,build,replay
from export import confirm


class TestLearner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.temp.name)
        cls.exe = cls.base/'boost'
        build(cls.exe)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.x = np.random.default_rng(416).integers(0,256,(384,37),dtype='u1')
        self.y = ((self.x[:,7]>144)&(self.x[:,10]<120)).astype('u1')
        self.model = self.base/'example.model'

    def test_signal(self):
        a = fit(self.exe,self.model,self.x,self.y,107)
        p = apply(self.exe,self.model,self.x)
        self.assertLess(replay(self.model,self.x,p),1.e-12)
        self.assertLess(a['loss'][-1],a['loss'][0])
        self.assertGreater(p[self.y==1,2].mean(),p[self.y==0,2].mean()+.5)
        b = fit(self.exe,self.model,self.x,self.y,107)
        self.assertEqual(a,b)
        self.assertNotEqual(a['model'],fit(self.exe,self.model,self.x,self.y,293)['model'])

    def test_equal_columns(self):
        x = np.ones_like(self.x)
        fit(self.exe,self.model,x,self.y,107)
        pred = apply(self.exe,self.model,x)
        expected = 32*self.y.mean()/(1+31*self.y.mean())
        np.testing.assert_allclose(pred,expected)

    def test_incomplete(self):
        self.model.write_text('0.25\n')
        with self.assertRaises(subprocess.CalledProcessError):
            apply(self.exe,self.model,self.x)

    def test_export_ambiguous(self):
        coords = np.arange(124).reshape(-1,1)
        rows = np.c_[coords,np.zeros((len(coords),3))]
        points = (np.array([[12.,0,0,1.]]),np.zeros((0,4)))
        for v in [np.ones(124),np.linspace(.03,.9,124),np.linspace(.03,.9,124).round(1)]:
            result = confirm([('fake',3,rows,points,None)],v)
            self.assertEqual(sum(result['fixed']['changed_marks']),0)
            self.assertEqual(sum(result['rank']['changed_marks']),0)
