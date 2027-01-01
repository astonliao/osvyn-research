from collections import Counter
from itertools import product,combinations
import tempfile
import unittest
import zlib

import numpy as np

from groups import repair,verify
from inference import family_interval
from native import equal_pairs,hamming
from related import matrices, mask_edges, components
from separation import parity,profile
from transfer import match


class Groups(unittest.TestCase):
    def test_exact(self):
        base = [0,0,0,1,1,2]
        options = list(combinations(range(len(base)),2))
        assignments = [x for x in product(range(3),repeat=len(base)) if Counter(x)==Counter(base)]
        for code in range(256):
            links = [e for k,e in enumerate(options[:8]) if code&(1<<k)]
            valid = [sum(a!=b for a,b in zip(x,base)) for x in assignments if all(x[i]==x[j] for i,j in links)]
            if not valid:
                with self.assertRaises(ValueError):
                    repair(base,links)
            else:
                report = repair(base,links)
                self.assertEqual(report["moved"],min(valid))
                verify(base,links,report)

    def test_parity(self):
        base = [0,0,1,1,2,2]
        links = [(0,2)]
        report = repair(base,links)
        self.assertEqual(report["bound"],1)
        self.assertEqual(report["moved"],2)
        self.assertTrue(parity(base,components(len(base),links))["excludes_bound"])
        self.assertEqual(verify(base,links,report),"reverse retention maximum")
        report["assigned"] = [1,1,1,1,2,2]
        with self.assertRaises(ValueError):
            verify(base,links,report)

    def test_transitive(self):
        base = [0,0,0,1,1,2]
        links = [(0,3),(3,5)]
        blocks = components(len(base),links)
        profile0 = profile(base,blocks,links)
        self.assertEqual(profile0["evaluation_exposed_to_fit"],1)
        report = repair(base,links)
        self.assertEqual(profile(report["assigned"],blocks,links)["mixed_groups"],0)
        self.assertEqual(report["assigned"][5],0)

    def test_reject(self):
        for item in ([[0,5]],[[-1,1]],[[0,1,2]],[[1.5,2]]):
            with self.assertRaises(ValueError):
                repair([0,1,2],item)
        with self.assertRaises(ValueError):
            repair([0,1,2],[[0,2]])

    def test_products(self):
        x = np.random.default_rng(327).integers(0,9,(11,41,31,8),dtype="u1")
        x[10] = x[1]
        c,d = matrices(x),matrices(x,True)
        for i,j in combinations(range(len(x)),2):
            p,q = x[i].astype(float),x[j].astype(float)
            self.assertAlmostEqual(c[i,j],(p*q).sum()/np.sqrt((p**2).sum()*(q**2).sum()))
            self.assertEqual(d[i,j],np.count_nonzero((p>0)!=(q>0)))
        self.assertEqual(mask_edges(c>.999),{(1,10)})

    def test_complete(self):
        self.assertEqual(hamming(zlib.compress(bytes([3,7])),zlib.compress(bytes([4,5]))),4)
        self.assertEqual(equal_pairs(["a","b","a","a"]),{(0,2),(2,3),(0,3)})

    def test_resample(self):
        vals = np.asarray([3.,3.,-2.])
        info = family_interval(vals,[0,0,1])
        self.assertEqual(info["mean"],[4/3])
        self.assertEqual(info["equal"],[.5])
        self.assertEqual(info["interval"],[[-2.],[3.]])
        self.assertEqual(info["families"],2)

    def test_budgets(self):
        self.assertEqual(match([.4,.7,.6,.6],[0,1,0,0]),(1,2,3))
        self.assertEqual(match([.4,.7,.6,.6],[0,0,1,0]),(1,1,3))
        self.assertEqual(match([.4,.7,.6,.6],[0,0,0,0]),(1,1,4))
        with self.assertRaises(ValueError):
            match([.8,.3],[1,0])


if __name__=="__main__":
    unittest.main()
