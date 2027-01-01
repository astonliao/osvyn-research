from fractions import Fraction as F
from pathlib import Path
import tempfile
import unittest

import numpy as np

from batches import PRIORS, confirmed, group, inspect_state, verify_policy
from certificate import alternatives, example, paired_counts, solve
from reader import require


class Batch(unittest.TestCase):
    def test_terminal(self):
        for sign,decision in ((0,"tie"),(1,"B"),(-1,"A")):
            expected,p = inspect_state([[sign]*6,[sign]*6], PRIORS["low"])
            self.assertEqual(expected,0)
            self.assertEqual(p[-1,-1],decision)
            self.assertEqual(len(p),1)

    def test_conditional(self):
        # Two equiprobable outcomes per check. At least two of three equal votes suffice.
        rows = [[-1,1]*3]*3
        cost,policy = inspect_state(rows,PRIORS["uniform"])
        self.assertEqual(cost,F(5,2))
        r = verify_policy(rows,PRIORS["uniform"],cost,policy)
        self.assertEqual(r["optimal_fixed"],2.5)
        self.assertEqual(r["per_decision"],{"A":108,"B":108})
        broken = dict(policy)
        broken[(-1,-1,-1)] = "A"
        with self.assertRaises(ValueError):
            verify_policy(rows,PRIORS["uniform"],cost,broken)

    def test_conflict(self):
        self.assertEqual(confirmed(["0=123","1=132"],3),(0,1,-1))
        for items in (["0=123","0=132"],["-1=123"],["0=333"]):
            with self.assertRaises(ValueError):
                confirmed(items,3)
        for groups in ([0,1,2,3,4,5],[0,1,1,1,3,3],[0.,1.,1.,1.,1.,1.]):
            with self.assertRaises(ValueError):
                group([[0]*6]*6,groups)

    def test_mixed_batch(self):
        # One batch with two opposite model preferences. Collapsing it gives a false assurance.
        rows = [[F(2,5),F(-1,3)]*3,[F(1,6),F(1,2)]*3]
        assumed = group(rows,[0,0])
        self.assertTrue(solve(assumed)["certified_now"])
        self.assertFalse(solve(rows)["certified_now"])
        self.assertLess(rows[0][1]+rows[1][0],0)

    def test_exact_integer_oracle(self):
        prior = PRIORS["low"]
        rows = [[3,-1,4,6,-3,1],[-5,5,4,-6,10,-1],[7,12,-3,-4,12,1]]
        cost,policy = inspect_state(rows,prior)
        from functools import lru_cache
        from itertools import product
        worlds = tuple(product(range(6),repeat=3))
        @lru_cache(None)
        def visit(options,indices):
            signs = {np.sign(sum(r[v] for r,v in zip(rows,w))) for w in options}
            if len(signs)==1:
                return F(0)
            return 1+min(sum(F(weight,sum(prior))*visit(tuple(w for w in options if w[i]==v),
                        tuple(j for j in indices if i!=j)) for v,weight in enumerate(prior)) for i in indices)
        self.assertEqual(cost,visit(worlds,(0,1,2)))
        verify_policy(rows,prior,cost,policy)


class Learning(unittest.TestCase):
    def setUp(self):
        import network as net
        net.setup()
        self.net = net

    def test_weights(self):
        n = self.net
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"fit.npz"
            model = n.Segment()
            n.save(model,path)
            h = n.fingerprint(model)
            self.assertEqual(n.fingerprint(n.restore(path,h)),h)
            with self.assertRaises(ValueError):
                n.restore(path,"bad")

    def test_same_batches(self):
        n = self.net
        order = list(n.schedule(256*31,17))
        self.assertEqual(len(order),10)
        self.assertEqual(sum(len(epoch) for epoch in order),2480)
        for epoch in order:
            np.testing.assert_array_equal(np.sort(np.concatenate([x for x,_ in epoch])),np.arange(256*31))

    def test_objectives(self):
        n = self.net
        torch = n.torch
        torch.manual_seed(17)
        model = n.Segment()
        logits = model(torch.randn(4,4,48,48))
        self.assertEqual(tuple(logits.shape),(4,4,48,48))
        truth = torch.randint(4,(4,48,48))
        obj = [n.objective(logits,truth,torch.ones(4),v) for v in (0,1)]
        self.assertNotEqual(float(obj[0].detach()),float(obj[1].detach()))
        for loss in obj:
            model.zero_grad()
            loss.backward(retain_graph=True)
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_nesting(self):
        n = self.net
        a = n.torch.eye(4)[:,1:,None,None]
        self.assertEqual(n.nested(a).flatten(1).tolist(),[[0,0,0],[1,0,0],[1,1,0],[1,1,1]])


if __name__=="__main__":
    unittest.main()
