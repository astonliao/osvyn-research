import itertools
import json
import math
import random
import tempfile
from pathlib import Path
import unittest
from types import SimpleNamespace

from archive import check
import courses
from suffix import reach
from timer import audit,one,strict,wraps,load
from trace import event,move,slope
import census
import score


def rows(n=22,y=2):
    return [(i*.9,0,y,1,i) for i in range(n+1)]


class CounterTest(unittest.TestCase):
    def test_original(self):
        x = audit(rows())['stats']
        self.assertEqual(len(x['supplement1']['times']),3)
        self.assertEqual(len(x['observed3']['times']),1)
        self.assertEqual(x['ordered3']['times'],x['observed3']['times'])

    def test_end(self):
        x = rows(21)
        snap = x[:]
        z = audit(x)
        self.assertTrue(z['inferred'])
        self.assertEqual(z['stats']['supplement3']['added'],1)
        self.assertEqual(z['stats']['observed3']['times'],[])
        self.assertEqual(snap,x)

    def test_exact(self):
        for n,y in [(21,3.),(20,0.),(22,0.)]:
            self.assertFalse(audit(rows(n,y))['inferred'])

    def test_gaps(self):
        a = rows()
        a.pop(4)
        z = audit(a)
        self.assertEqual(z['discontinuities'],1)
        self.assertEqual(len(z['stats']['ordered1']['times']),2)
        self.assertFalse(z['stats']['ordered3']['times'])

    def test_regression(self):
        a = rows()
        a[6] = (*a[6][:4],2)
        self.assertFalse(audit(a)['stats']['ordered3']['times'])

    def test_congruence(self):
        for i,j in itertools.product(range(31),repeat=2):
            z = audit([(0,0,0,0,i),(1,0,0,0,j)])
            self.assertEqual(z['wraps'],int(i%7==0 and j%7==1))

    def test_elapsed(self):
        for dt in (5,10):
            a = [(dt*(i-1)/7,0,0,1,i) for i in range(9)]
            self.assertEqual(audit(a)['stats']['ordered1']['times'],[float(dt)])

    def test_malformed(self):
        for r in [[],rows()[::-1],[(0,0,0,0,.1)],[(0,math.nan,0,0,1)]]:
            with self.assertRaises(ValueError):
                audit(r)

    def test_clock_tie(self):
        a = rows()
        a[8] = (a[7][0],*a[8][1:])
        self.assertEqual(audit(a)['duplicate_ticks'],1)
        self.assertFalse(audit(a)['stats']['ordered3']['times'])

    def test_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'demo.csv'
            p.write_text('t,py,px,pz,acc_gate_idx\n0,2,3,4,5\n')
            self.assertEqual(load(p),[(0,3,2,4,5)])
            p.write_text('t,py,px,pz,acc_gate_idx,t\n')
            with self.assertRaises(ValueError):
                load(p)


class DynamicsTest(unittest.TestCase):
    def test_normal(self):
        self.assertEqual(event([0.,0.,1.],[2.,0.,1.],[1.,0.,1.,1.,0.,0.]),(.5,True))

    def test_edge(self):
        self.assertEqual(event([0.,.625,1.],[1.,.625,1.],[1.,0.,1.,1.,0.,0.]),(1.,False))

    def test_backward(self):
        self.assertEqual(event([1.,0.,1.],[0.,0.,1.],[1.,0.,1.,1.,0.,0.]),(-1,False))

    def test_floor(self):
        x = [0,0,2,0,0,0,1,0,0,0,0,0,0,9.81]
        self.assertEqual(normed:=slope(x,[9.81,0,0,0],[0,0,0,.04,.04,0]),(0.,)*14)
        self.assertEqual(move(x,normed,.0025),x)

    def test_distinct(self):
        samples = set()
        for family,lo,n in [('fit',100,24),('development',200,12),('eight',400,16),
                            ('long',300,16),('high',500,16)]:
            for i in range(lo,lo+n):
                track = courses.layout(family,i)
                sig = tuple(sorted(round(math.dist(a[:3],b[:3]),7) for a,b in itertools.combinations(track,2)))
                self.assertGreater(sig[0],.25)
                self.assertNotIn(sig,samples)
                samples.add(sig)
        self.assertEqual(len(samples),84)


class BoundsTest(unittest.TestCase):
    gate = [10,0,1,1.,0.,0.]

    def test_stationary(self):
        lower,upper = reach(3,[0,0,1],[0]*3,self.gate)
        self.assertGreater(lower,3.65)
        self.assertLessEqual(lower,3+math.sqrt(20/46))
        self.assertEqual(upper,24.)

    def test_aperture(self):
        self.assertEqual(reach(1,[10,.625,1],[-10,0,0],self.gate),(1,24.))
        self.assertGreater(reach(1,[10,4,1],[0]*3,self.gate)[0],1)

    def test_refuse(self):
        for bad in [([51,0,0],self.gate),([0,0,0],[0]*6),([math.inf,0,0],self.gate)]:
            with self.assertRaises(ValueError):
                reach(.1,[0,0,0],*bad)

    def test_maximum(self):
        self.assertEqual(reach(23.9,[0,0,1],[-5,0,0],self.gate),(24.,24.))

    def test_constant_acceleration(self):
        rng = random.Random(202)
        for i in range(500):
            v = rng.uniform(-20.,20.)
            a = rng.uniform(1.,46.)
            t = (math.sqrt(v*v+20*a)-v)/a
            h = .005
            left = math.floor(t/h)*h
            p = lambda x:v*x+a*x*x/2
            impact = left+h*(10-p(left))/(p(left+h)-p(left))
            self.assertLessEqual(reach(0,[0,0,1],[v,0,0],self.gate)[0],impact+1.e-10)

    def test_paired(self):
        a,b = SimpleNamespace(score=11.,ok=True),SimpleNamespace(score=24.,ok=False)
        r = score.estimate_prefix([(a,b,(11.,11.,11.,False),(10.,10.5,24.,True))])
        self.assertTrue(r['imputed_reversal'])
        self.assertEqual(r['false_finishes'],[0,1])
        self.assertEqual(r['kinematic'][2],0)

    def test_coverage(self):
        a,b = SimpleNamespace(score=10.,ok=True),SimpleNamespace(score=8.,ok=True)
        with self.assertRaises(ValueError):
            score.estimate_prefix([(a,b,(10.,10.,10.,False),(7.,9.,24.,True))])

    def test_percentiles(self):
        self.assertEqual(census.interval([]),None)
        self.assertEqual(census.interval([5]*10),[5,5])


if __name__=='__main__':
    unittest.main()
