import itertools
import io
import unittest
import numpy as np
import streams
import watch


class Tests(unittest.TestCase):
    def test_notifier_matches_streaming_buffer(self):
        for a in itertools.product((0,1,2),repeat=6):
            ref = []
            buf = []
            for now,v in enumerate(a):
                buf = (buf+[v])[-5:]
                if len(buf)==5 and buf.index(max(buf))==2:
                    ref.append(now-2)
            self.assertEqual(watch.peaks(a,2).tolist(),ref)

    def test_future_perturbation(self):
        rng = np.random.default_rng(91)
        train = rng.normal(size=500)
        test = rng.normal(size=460)
        p = rng.normal(size=200)
        a = watch.scores(train,test,p,(4,8,16))
        test[350:] += 1e5
        p[100:] += 1e5
        b = watch.scores(train,test,p,(4,8,16))
        for k in a:
            np.testing.assert_array_equal(a[k][:100],b[k][:100])
            x = watch.packets(a[k],0)
            y = watch.packets(b[k],0)
            np.testing.assert_array_equal(x[x[:,3]<350],y[y[:,3]<350])

    def test_label_does_not_move_a_page(self):
        p = np.array([[5.,0,260,268],[4.,0,279,287],[3.,0,301,309]])
        channels = [('x',500,[(260,264),(279,300)])]
        m,_,d = watch.assess(p,channels,1,True)
        self.assertEqual(m['matched']['false'],1)
        self.assertEqual(m['matched']['hits'],1)
        self.assertEqual(m['backdated']['hits'],2)
        self.assertEqual(d[1],8)
        self.assertEqual(m['late_pages'],1)

    def test_repeat_and_first_announcement(self):
        a = np.array([[9.,0,300,308],[8.,0,273,281],[7.,0,350,358]])
        channels = [('x',600,[(270,315),(345,358)])]
        m,rows,d = watch.assess(a,channels,2,True,8)
        self.assertEqual(m['matched']['hits'],2)
        self.assertEqual(d,{0:11,1:13})
        self.assertEqual(m['matched']['unmatched'],1)
        self.assertEqual(m['matched']['repeats'],1)
        self.assertEqual(m['matched']['mean_delay'],12)
        self.assertEqual(m['transferred']['hits'],1)
        self.assertEqual(rows[0,5],24)

    def test_unreachable_event(self):
        m,_,_ = watch.assess(np.empty((0,4)),[('c',500,[(12,18)])],1,True)
        self.assertFalse(m['reachable'])
        self.assertIsNone(m['matched']['mean_delay'])

    def test_baseline_fitted_on_train(self):
        train = np.linspace(-1,1,80)
        test = np.sin(np.arange(400))
        p = test[250:-10].copy()
        a = watch.scores(train,test,p,(4,))
        self.assertTrue(np.all(a['lstm8']==0))
        with self.assertRaises(ValueError):
            watch.scores(train,test,p[:-1],(4,))

    def test_shapes_and_invalid(self):
        b = io.BytesIO()
        x = np.arange(75,dtype='<f8').reshape(3,25)
        np.save(b,x,allow_pickle=False)
        self.assertEqual(streams.read_array(b.getvalue(),25),[0,25,50])
        for raw in [b.getvalue()[:-1],b'BAD',b.getvalue()+b'junk']:
            with self.assertRaises(ValueError):
                streams.read_array(raw,25)
        with self.assertRaises(ValueError):
            streams.read_array(b.getvalue(),55)

    def test_ridge_scalar_oracle(self):
        for a in [np.linspace(-1,1,80),np.ones(100),np.random.default_rng(78).normal(size=180)]:
            mean,w,_,_ = watch.fit(a)
            rows = [list(v-mean for v in a[i:i+13]) for i in range(len(a)-12)]
            reg = .001*len(rows)*max(float(a.var()),.0001)
            gradient = [sum((sum(c*t for c,t in zip(w,row[:12]))-row[-1])*row[j]
                            for row in rows)+reg*w[j] for j in range(12)]
            np.testing.assert_allclose(gradient,np.zeros(12),atol=1e-9)

    def test_tie_order(self):
        p = watch.ordered([np.array([[1.,1,280,288],[1.,0,300,308],[1.,0,279,287]])])
        self.assertEqual(p[:,2].tolist(),[279,300,280])

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            watch.peaks([1,float('nan'),2],1)
        with self.assertRaises(ValueError):
            watch.fit(np.ones(4))


if __name__=='__main__':
    unittest.main(verbosity=2)
