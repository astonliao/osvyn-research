import unittest
import geometry as g
import arrival
from timer import audit


class Timing(unittest.TestCase):
    gate = [0,0,0,1,0,0]

    def test_linear(self):
        rows = [(0,-2,0,0,21),(1,2,0,0,22)]
        self.assertAlmostEqual(g.crossing(rows,self.gate),.5)
        self.assertIsNone(g.crossing(rows[::-1],self.gate))

    def test_width(self):
        rows = [(0,-1,.72,0,21),(1,0,.72,0,22)]
        self.assertEqual(g.crossing(rows,self.gate),1)
        self.assertIsNone(g.crossing(rows,self.gate,1.25))

    def test_angled(self):
        rows = [(0,1,1,3.2,14),(1,1,5,3.2,15)]
        self.assertAlmostEqual(g.crossing(rows,[1,2,3,0,1,0]),.25)

    def test_undefined(self):
        self.assertIsNone(g.feature([(0,-1,2,3,21),(.1,-2,2,3,21)],self.gate))
        self.assertEqual(g.predict(None,dict(median=.4,adjustment=.1))['corrected'],.4)

    def test_changing_suffix(self):
        rows = [(0,-2,3,0,6),(.1,-1.5,2,0,7),(.2,-.5,1,0,7),(.25,.2,0,0,8)]
        _,a = g.inspect(rows,1,self.gate)
        _,b = g.inspect(rows[:-1]+[(1,200,0,0,8)],1,self.gate)
        self.assertEqual([x['raw'] for x in a],[x['raw'] for x in b])
        self.assertNotEqual(a[0]['target'],b[0]['target'])

    def test_unresolved(self):
        rows = [(0,-3,0,0,20),(1,-2,2,0,21)]
        c,p = g.inspect(rows,1,self.gate)
        self.assertIsNone(c[0]['crossing'])
        self.assertFalse(p)
        self.assertTrue(audit(rows)['inferred'])

    def test_earlier(self):
        self.assertEqual(arrival.other([(0,-2),(1,0)],[(2,-3),(3,-2)])['previous'],1)
        self.assertAlmostEqual(arrival.other([(0,-2),(1,0)],[(2,-3),(3,-2)])['average'],4/3)

    def test_clipping(self):
        self.assertEqual(g.predict(50,dict(median=.1,adjustment=.2))['corrected'],2)
        self.assertIsNone(arrival.other([],[(2,0)]))
        self.assertIsNone(arrival.other([(0,-1),(1,-1)],[(2,-2),(3,-1)]))
