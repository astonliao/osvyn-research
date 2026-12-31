import csv
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
import numpy as np
import alignment
import online
import streams
import watch


class Operator(unittest.TestCase):
    def test_never_announce_at_peak(self):
        m = online.Monitor([1.]*100,16,.1)
        for _ in range(12):
            m.observe(1.,None)
        packets = [m.observe(1. if i!=18 else 10.,1.) for i in range(40)]
        self.assertTrue(any(packets))
        for t,page in enumerate(packets,start=12):
            if page is not None:
                self.assertEqual((page[0]+8,page[1]),(t,t))

    def test_gap_rejected(self):
        m = online.Monitor([1.]*100,16,1)
        for _ in range(12):
            m.observe(1.,None)
        m.observe(.6,1.)
        with self.assertRaises(ValueError):
            m.observe(.2,None)
        with self.assertRaises(ValueError):
            m.observe(float('nan'),.8)

    def test_independent_ridge(self):
        x = np.random.default_rng(42).normal(size=200)
        w,center,scale = online.ridge(x.tolist())
        c,u,s,_ = watch.fit(x)
        np.testing.assert_allclose(w,u,atol=1e-10)
        self.assertAlmostEqual(c,center)
        self.assertAlmostEqual(s,scale)

    def test_archive_shift(self):
        v = np.sin(np.arange(900)).tolist()
        p = v[250:-10]
        ref = alignment.reconstruct(v,p,250)
        diffs = alignment.compare(v,p,ref,'example')
        self.assertEqual(diffs[250],[0.,0.])
        for j in (249,251):
            self.assertGreater(diffs[j][1],.1)

    def test_forecast_alignment(self):
        train = np.sin(np.arange(200)).tolist()
        held = np.sin(np.arange(400)).tolist()
        m = online.Monitor(train,16,0.)
        for x in held[:250]:
            m.observe(x,None)
        issued = [m.observe(x,0.) for x in held[250:-10]]
        scored = watch.scores(train,held,[0.]*140,(16,))['median16']
        expected = watch.packets(scored,0)
        self.assertEqual([p[0] for p in issued if p],expected[:,2].tolist())


def demonstrate(folder,dev):
    """Replay the E-1 CSV entry point on archived samples only."""
    cache = folder/'cache'
    train,test,forecast = streams.unpack((cache/'E-1.bin').read_bytes())
    a,b,c = [folder/k for k in ['train.csv','readings.csv','online.csv']]
    with a.open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['value'])
        w.writerows([v] for v in train)
    with b.open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['value','prediction'])
        for i,v in enumerate(test[:-10]):
            w.writerow([v,'' if i<250 else forecast[i-250]])
    cut = dev['measurements'][dev['candidate']]['cutoff']
    online.execute(a,b,c,16,cut)
    with c.open(newline='') as f:
        rows = list(csv.DictReader(f))
    if not any((int(x['peak_tick']),int(x['decision_tick']))==(5024,5032) for x in rows):
        raise ValueError('Late notice did not reproduce')
    print('Real E-1 example. Peak 5024, alert 5032, label ended at 5030.')


if __name__=='__main__':
    unittest.main(verbosity=2)
