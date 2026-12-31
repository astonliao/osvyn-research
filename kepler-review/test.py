import itertools
import math
from pathlib import Path
import tempfile
import unittest
import numpy as np

import data
import evaluate as ev
import model
import route


class Checks(unittest.TestCase):
    def test_binomial_oracle(self):
        for n in [0,1,10,100,430]:
            for p in [.05,.5,.95]:
                for k in set([0,n//2,n,int(p*n)]):
                    expected = math.fsum(math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(k+1))
                    self.assertAlmostEqual(route.lower_tail(k,n,p),expected,places=11)

    def test_holm_order_including_ties(self):
        tests = [dict(p=p) for p in [.2,.01,.01,.011]]
        route.adjust(tests)
        self.assertEqual([r['holm'] for r in tests],[.2,.04,.04,.04])

    def test_source_error_not_row_error(self):
        group, = route.group([('a','1',.95,1),('a','2',.2,1)])
        self.assertTrue(group.wrong)
        self.assertEqual(group.fn,1)
        self.assertEqual(group.confidence,.8)
        self.assertEqual(group.action,'any_positive')

    def test_insufficient_support(self):
        gs = route.group([(str(i),'e',1,1) for i in range(80)])
        cuts = route.calibrate(gs)['policies']['holm']
        self.assertTrue(all(v is None for v in cuts.values()))
        self.assertFalse(route.accept(gs[0],cuts))

    def test_different_cutoffs(self):
        gs = route.group([(str(i),'e',.1,0) for i in range(180)] +
                         [(str(i),'e',.99,1) for i in range(180,380)] +
                         [(str(i),'e',.90,0) for i in range(380,440)])
        cuts = route.calibrate(gs)['policies']
        self.assertEqual(sum(route.accept(g,cuts['holm']) for g in gs),380)
        self.assertEqual(sum(route.accept(g,cuts['shared']) for g in gs),200)

    def test_fail_closed(self):
        for bad in [float('nan'),float('inf'),1.1,-.01]:
            with self.assertRaises(ValueError):
                route.group([('a','1',bad,0)])
        with self.assertRaises(ValueError):
            route.group([('a','1',.1,1)]*2)
        with self.assertRaises(ValueError):
            route.group([('a','1',.1,1)],False)

    def test_reject_crossing(self):
        with tempfile.TemporaryDirectory() as folder:
            train,cal,query,out = (Path(folder,x) for x in ['t','c','q','o'])
            train.write_text('group\na\n')
            cal.write_text('group,event,score,label\nb,1,0.8,1\n')
            for k in ('a','b','=1'):
                query.write_text('group,event,score\n'+k+',2,0.85\n')
                with self.assertRaises(ValueError):
                    route.route(train,cal,query,out)
                self.assertFalse(out.exists())
            query.write_text('group,event,score\nc,2,0.85\n')
            self.assertEqual(route.route(train,cal,query,out)['review'],1)
            self.assertIn('review',out.read_text())

    def test_same_star_different_event(self):
        import check_split
        files = dict(train=[(10,1)],val=[(11,1)],test=[(10,2),(10,3)])
        self.assertEqual(check_split.inspect(files)['overlap']['train_test'],[1,2])
        files['test'].append((10,1))
        with self.assertRaises(ValueError):
            check_split.inspect(files)

    def test_tie_handling(self):
        t = np.array([2,1,0,2])
        p = np.array([.9,.9,.6,.6])
        for order in itertools.permutations(range(4)):
            m = ev.classify(t[list(order)],p[list(order)])
            self.assertEqual(m['auc'],.5)
            self.assertEqual(m['ap'],.5)

    def test_mirror(self):
        a,b = np.linspace(-2,2,2001),np.arange(201)/100
        f = model.features(a,b)
        np.testing.assert_array_equal(model.features(a[::-1],b[::-1]),np.r_[f[:401][::-1],f[401:][::-1]])
        a[0] = np.nan
        with self.assertRaises(ValueError):
            model.features(a,b)

    def test_malformed_records(self):
        for b in [b'',b'x',b'x'*19,b'\x01'+b'\0'*16]:
            with self.assertRaises(ValueError):
                list(data.records(b))

    def test_corrupt_cached_file(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder,'shard').write_bytes(b'untrusted')
            with self.assertRaises(ValueError):
                data.fetch(folder,'shard',{'sha256':'0'*64})

    def test_calibration_preserves_ties(self):
        import followup
        p = np.array([.01,.15,.33,.64,.64,.64,.64,.64])
        labels = np.array([0,1,0,1,0,1,1,1])
        w = followup.platt(p,labels)
        after = followup.sigmoid(np.dot(followup.design(p),w))
        self.assertGreater(w[1],0.)
        self.assertEqual(followup.tie(after),5)
        self.assertTrue(np.all(np.diff(after)>=0))

    def test_calibration_products(self):
        import followup
        import warnings
        p = np.linspace(.01,.96,2035)
        y = (np.arange(len(p))%4==0)|(p>.4)
        with warnings.catch_warnings():
            warnings.simplefilter('error',RuntimeWarning)
            w = followup.platt(p,y)
            q = followup.sigmoid(np.dot(followup.design(p),w))
        self.assertTrue(np.isfinite(q).all())
        self.assertGreater(w[1],0.)
        self.assertLess(abs(math.fsum(q-y)),1e-5)
        logs = [math.log(t/(1.-t)) for t in p]
        self.assertLess(abs(math.fsum(d*x for d,x in zip(q-y,logs))),1e-5)

    def test_miscalibrated_fit_is_rejected(self):
        import check_intervention as audit
        observations = [(None,False),(None,True)]*100
        self.assertEqual(audit.check_fit(observations,[.5]*200,0.,1.),0.)
        with self.assertRaisesRegex(ValueError,'gradient'):
            audit.check_fit(observations,[.5]*200,.03,1.)

    def test_silent_head_reproducer(self):
        import torch
        features = torch.tensor([[-3.,-1.],[-1.,-2.]])
        deactivated = torch.nn.ReLU()(features)
        changed = torch.nn.LeakyReLU(.1)(features)
        self.assertEqual(len(deactivated.sum(1).unique()),1)
        self.assertEqual(len(changed.sum(1).unique()),2)

    def test_gate_with_no_promotions(self):
        g = route.group([(str(i),'e',.05,0) for i in range(300)])
        stats = ev.compare(g,route.calibrate(g)['policies'])
        self.assertFalse(ev.judge(stats,dict(auc=.99,ap=.96))['primary'])


if __name__=='__main__':
    unittest.main(verbosity=2)
