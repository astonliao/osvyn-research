import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch
import diffusion as d
import measure as m
import source as s
import audit


class TestDiffusion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d.configure()

    def test_identity(self):
        rng = np.random.default_rng(1)
        data = rng.integers(0,256,(2,24,36,3),dtype=np.uint8)
        np.testing.assert_equal(d.grid(d.img_tensor(data)),data)

    def test_rotation(self):
        x,z = torch.randn(2,2,1,2),torch.randn(2,2,1,2)
        t = x.new_tensor(.79)
        u,v = d.rotate(x,z,t)
        a,b = d.rotate(u,v,-t)
        torch.testing.assert_close(a,x)
        torch.testing.assert_close(b,z)

    def test_reverse_oracle(self):
        x,z = torch.randn(4,3,24,36),torch.randn(4,3,24,36)
        def oracle(y,a):
            return d.rotate(x,z,a)[1]
        recovered = d.reverse(oracle,z,1.)
        torch.testing.assert_close(recovered,x,atol=3e-6,rtol=3e-6)

    def test_gradient(self):
        net = d.Velocity()
        x = torch.randn(3,3,24,36)
        v = net(x,torch.Tensor([0.,.4,1.]))
        self.assertEqual(x.shape,v.shape)
        v.mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_galleries(self):
        rows = s.catalog()
        split = s.parts(rows)
        for phase in ('dev','test'):
            kept = m.eligible(rows,split,phase,True)
            self.assertFalse(phase=='dev' and any(split[i]=='test' for i in kept))
            self.assertTrue(all(split[i]==phase for i in m.truth(rows,split,phase)))
        names = [set(r[2] for r,a in zip(rows,split) if a==p) for p in ('fit','dev','test')]
        self.assertEqual(list(map(len,names)),[119,6,25])
        self.assertEqual(len(set.union(*names)),sum(map(len,names)))

    def test_rights(self):
        with self.assertRaisesRegex(ValueError,'rights'):
            s.select([('00','file',['EO123'],['Lycaenidae'],['x'],'a','unknown','CC0','x_001')])

    def test_grid_axes(self):
        rng = np.random.default_rng(42)
        x = rng.integers(256,size=(3,24,36,3),dtype=np.uint8)
        for k in ('rgb','structure'):
            dist = m.distances(x,x,k)
            np.testing.assert_allclose(np.diag(dist),0.,atol=1.e-7)
            np.testing.assert_allclose(dist,dist.T)
        mean,variance,_ = m.moments(x.astype(float))
        np.testing.assert_allclose(mean[:,6],x[:,:4,8:12,0].mean(axis=(1,2)))
        np.testing.assert_allclose(variance[:,10],x[:,:4,12:16,1].var(axis=(1,2)))

    def test_uniform_ssim(self):
        a = np.full((1,24,36,3),100,np.uint8)
        b = np.full((1,24,36,3),50,np.uint8)
        self.assertAlmostEqual(float(m.distances(a,b,'structure')[0,0]),np.sqrt(2500/(12500+2.55**2)))
        self.assertEqual(m.distances(a,b,'rgb')[0,0],50.)

    def test_runner_up(self):
        r = m.rank(list(range(6)),[1.,1.1,2.,3.,4.,5.],[0,0,1,2,3,4])
        self.assertAlmostEqual(r[1],1/1.1)
        self.assertEqual(r[-1],.5)
        self.assertEqual(r[2],5/15.1)

    def test_exclusion(self):
        rows = s.catalog()
        split = s.parts(rows)
        targets = m.truth(rows,split,'dev')
        idx = m.eligible(rows,split,'dev',True)
        matrix = np.random.default_rng(17).random((24*len(targets),len(rows)))
        _,cases,_ = m.trial(matrix,rows,idx,targets)
        for x in cases[1::2]:
            self.assertNotIn(x['origin'],[rows[i][0] for i in x['ids']])

    def test_resampling(self):
        groups = np.array(list('aabbccdd'))
        hit = np.array([1,0,1,1,0,0,0,0],dtype=bool)
        order = np.array([4,3,0,7,6,5,1,2])
        fast = m.bootstrap(groups,{'k':(order,hit)},31)['k']
        slow = []
        for rep in np.random.default_rng(935).multinomial(4,[.25]*4,size=31):
            ranks = [i for i in order for j in range(rep[i//2])]
            slow.append(hit[ranks[:4]].mean()*100)
        np.testing.assert_array_equal(fast,slow)

    def test_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/(s.catalog()[0][5].split('/')[-1]+'.jpg')
            path.write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError,'mismatch'):
                s.images(tmp)

    def test_holdout(self):
        with self.assertRaises(ValueError):
            m.truth([],[],'fit')
        with self.assertRaises(ValueError):
            d.generate(None,'fit',None)

    def test_cutoff_tie(self):
        order = m.ordering([1.,1.,0.],['b','a','z'])
        np.testing.assert_equal(m.selected(order,2),[False,True,True])


if __name__=='__main__':
    unittest.main()
