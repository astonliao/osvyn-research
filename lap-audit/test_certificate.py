import itertools
import unittest
from certificate import decide,fastest


class Certificate(unittest.TestCase):
    def test_bruteforce(self):
        # Each choice induces a different interval and ledger position.
        choices = [([0,0,-1,1],-1),([0,1,0,0],0),([0,1,2,3],2),
                   ([0,0,-1,-1],-1),([0,0,2,2],2),([0,3,1,2],0)]
        for sample in itertools.product(choices,repeat=4):
            obs,vals = zip(*sample)
            answer = decide(obs,vals)
            def valid(pulled):
                ranges = [(v,v) if i in pulled else (b-y,c-x)
                          for i,((x,y,b,c),v) in enumerate(sample)]
                totals = [sum(z) for z in itertools.product(*ranges)]
                return min(totals)>0 or max(totals)<0 or min(totals)==max(totals)
            best = next(n for n in range(5) if any(valid(s) for s in itertools.combinations(range(4),n)))
            self.assertEqual(best,answer['checks']['minimum'])
            self.assertTrue(valid(answer['witness']))

    def test_reject(self):
        for bad in ([[0,1,2,3]],[[1,0,1,1]],[[1.1,2,4,4]]):
            with self.assertRaises(ValueError):
                decide(bad,[0])

    def test_tie(self):
        out = fastest([['a','15.9'],['b','16']],[['c','15.900'],['d','16'],['e','14']])
        self.assertEqual(out['required_worst_case'],2)
        self.assertEqual(out['contenders'][1]['minimum_delay'],'1')

    def test_duplicates(self):
        with self.assertRaises(ValueError):
            fastest([['a','15']],[['a','16']])
        with self.assertRaises(ValueError):
            fastest([['a','14']],[])
