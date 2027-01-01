"""Exhaust all partial bijections and all short proofs for 2x2, independent of optimizer."""
import itertools
import random
import unittest

import proof as p


def row(i,first,second,d=(1.,1.1,3.)):
    return dict(tie=str(i),files=[first,second,'A9'],d=list(d))


def order(trials,world):
    def key(r):
        pair = frozenset(r['files'][:2])
        linked = any(frozenset(e)==pair for e in world)
        x,y,z = r['d']
        return x/(z if linked else y),r['tie']
    return sorted(map(key,trials))


def brute(trials,world,options,k):
    real = order(trials,world)
    choices = set(key for score,key in real[:k])
    for n in range(len(options)+1):
        for disclosed in itertools.combinations(options,n):
            forced = world.intersection(disclosed)
            possible = [w for w in worlds(options) if w.intersection(disclosed)==forced]
            scores = [item for alt in possible for item in order(trials,alt)]
            if max(r for r in scores if r[1] in choices)<min(r for r in scores if r[1] not in choices):
                return n


def worlds(edges):
    for n in range(len(edges)+1):
        for group in itertools.combinations(edges,n):
            if len(set(itertools.chain(*group)))==n*2:
                yield set(group)


class Certificates(unittest.TestCase):
    def setUp(self):
        self.rows = [row(0,'A1','B1'),row(1,'A1','A2',(1.,2.,3.))]
        self.link = [('A1','B1')]

    def test_direct(self):
        cert,stats = p.solve(self.rows,self.link,1)
        self.assertEqual(cert['selected'],['0'])
        self.assertTrue(p.verify(self.rows,1,cert))
        self.assertEqual(stats['disclosed'],1)

    def test_omission(self):
        cert,_ = p.solve(self.rows,self.link,1)
        cert['yes'] = []
        with self.assertRaises(ValueError):
            p.verify(self.rows,1,cert)

    def test_negative(self):
        cert,stats = p.solve(self.rows,[],1)
        self.assertEqual(cert['selected'],['1'])
        self.assertEqual(stats['negative'],1)
        self.assertTrue(p.verify(self.rows,1,cert))
        cert['no'] = []
        with self.assertRaises(ValueError):
            p.verify(self.rows,1,cert)

    def test_one_yes_rules_out_many(self):
        trials = [row(i,'A1','B'+str(i)) for i in range(2,9)] + self.rows
        cert,stats = p.solve(trials,self.link,2)
        self.assertEqual(stats['disclosed'],1)
        # Tie 0 wins the alternate common cutoff even at its worst score.
        self.assertEqual(stats['distinct_pairs'],8)
        self.assertEqual(stats['critical_at_best_cut'],7)
        self.assertEqual(cert['cut'],[1/1.1,'0'])
        self.assertEqual(cert['yes'],self.link)
        self.assertTrue(p.verify(trials,2,cert))

    def test_malformed(self):
        for links in [[('A1','B3'),('A2','B3')],[('A0','A2')],self.link*2]:
            with self.assertRaises(ValueError):
                p.solve(self.rows,links,1)
        for add in [self.rows[0],row(3,'A1','A1'),row(4,'A1','B1',(1.,0.,1.)),
                    row(5,'A1','A2',(1.,1.,float('inf')))]:
            with self.assertRaises(ValueError):
                p.solve(self.rows+[add],[],1)

    def test_forgery(self):
        cert,_ = p.solve(self.rows,self.link,1)
        for change in [dict(selected=['1']),dict(yes=[],no=self.link),
                       dict(no=self.link),dict(cut=[.01,'0']),dict(selected=['0','0'])]:
            with self.assertRaises(ValueError):
                p.verify(self.rows,1,{**cert,**change})

    def test_zeros(self):
        self.assertEqual(p.ratio(0.,0.),1.)
        self.assertEqual(p.ratio(0.,1.),0.)
        cert,_ = p.solve([row(0,'A1','B1',(0.,0.,1.)),self.rows[1]],self.link,1)
        self.assertEqual(cert['selected'],['0'])

    def test_odd_cycle(self):
        self.assertEqual(len(p.cover({(1,2),(2,3),(1,3)})),2)

    def test_realizable_minima(self):
        pairs = list(itertools.product(('A1','A2'),('B1','B2')))
        rng = random.Random(129)
        count = 0
        for _ in range(20):
            trials = [row(i,*rng.choice(pairs),sorted(rng.choices(range(1,9),k=3))) for i in range(8)]
            for world in worlds(pairs):
                for k in (1,4,7):
                    cert,stats = p.solve(trials,list(world),k)
                    self.assertTrue(p.verify(trials,k,cert))
                    self.assertEqual(cert['selected'],sorted(x[1] for x in order(trials,world)[:k]))
                    self.assertEqual(stats['disclosed'],brute(trials,world,pairs,k))
                    count += 1
        self.assertEqual(count,420)


if __name__=='__main__':
    unittest.main()
