import unittest
import numpy as np
from exposure import design, combine, orient, measure


class Exposure(unittest.TestCase):
    def fixtures(self):
        groups=[i//2 for i in range(106)]+list(range(80,230))
        return [(i,i+1) for i in range(0,106,2)],list(range(256)),groups

    def test_isolation(self):
        pairs,ids,labels = self.fixtures()
        orig = design(pairs,ids,labels,701)
        self.assertEqual(orig,design(pairs,ids,labels,701))
        for seed in range(50):
            q = design(pairs,ids,labels,seed)
            a,b = map(set,q["arms"])
            self.assertEqual(set(q["common"]),a&b)
            self.assertEqual(len(a-b),26)
            self.assertFalse((a|b).intersection(q["anchors"]+q["sentinel"]))

    def test_missing(self):
        pairs,ids,labels = self.fixtures()
        with self.assertRaises(ValueError):
            design(pairs,ids[:-1],labels,701)

    def test_crossover(self):
        x,y=orient(np.ones(54),np.zeros(54))
        self.assertEqual(x.sum(),26)
        self.assertTrue((x+y==1).all())
        self.assertEqual(x[25],1)
        self.assertEqual(x[26],0)

    def test_block_sampling(self):
        records = [{i:np.full(3,v) for i in range(52)} for v in [-.25,.75]]
        result = combine(records)
        self.assertEqual(result["interval"],[.25,.25])
        self.assertEqual(result["families"],52)
        self.assertFalse(result["passed"])

    def test_score(self):
        plan = design(*self.fixtures(),701)
        y = (np.arange(64)[None,:]<np.arange(1,55)[:,None]).astype("u1")
        a,b = y.copy(),y.copy()
        a[26:52]=0
        b[:26]=0
        out,d = measure(plan,[a,b],y)
        self.assertEqual(out["wins"],52)
        self.assertAlmostEqual(out["effect"],1/3)
        self.assertEqual(out["sentinel_difference"],0)
        plan["mates"].reverse()
        with self.assertRaises(ValueError):
            measure(plan,[a,b],y)


if __name__=="__main__":
    unittest.main()
