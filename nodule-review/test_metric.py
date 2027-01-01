import itertools
import unittest
import numpy as np
from export import partition,ranks,compress
from froc import curves,operating,simulate,Evidence,report


def example(subject,positive,negative):
    return Evidence(subject,2,np.ones(len(positive)),np.array(positive,dtype=float),
                    np.array(negative,dtype=float),len(negative),len(negative))


class Curve(unittest.TestCase):
    def test_all_thresholds(self):
        for a,b,c in itertools.product([.1,.4,.7],repeat=3):
            for d in [-np.inf,.1,.4,.7,.9]:
                records = [example('a',[c,d],[a,b])]
                x,y = curves(records)
                self.assertTrue(np.array_equal(operating(records)[0],x))
                for r,v in zip((.125,.25,.5,1,2,4,8),x):
                    expected = max([0]+[(int(c>=t)+int(d>=t))/2 for t in [a,b,c,d]
                                        if t>-np.inf and int(a>=t)+int(b>=t)<=r])
                    self.assertEqual(v,expected)

    def test_missing_and_empty(self):
        samples = [example('a',[-np.inf],[]),example('b',[],[])]
        self.assertEqual(report(samples)['average'],0.)

    def test_pressure_from_empty_scan(self):
        samples = [example('a',[1.],[2.,3.]),example('b',[],[])]
        self.assertEqual(operating(samples)[0][3],1)
        self.assertEqual(operating(samples[:1])[0][3],0)

    def test_whole_patients(self):
        a = [example('a',[.5,.7],[.35,.30]),example('b',[.4],[.8,.55]),example('a',[],[.3])]
        ws = np.array([[2,0],[1,1],[0,2]])
        all_rows = simulate(a,ws,['a','b'])
        for row,(i,j) in zip(all_rows,ws):
            np.testing.assert_equal(row[:7],operating(i*[a[0],a[2]]+j*[a[1]])[0])

    def test_single_observed_tie(self):
        d=[example('p',[.5],[.5,.5])]
        v = report(d)
        self.assertEqual(v['sensitivities'][3],0)
        self.assertEqual(v['linear'][3],.5)


class Export(unittest.TestCase):
    def test_discarded(self):
        a = np.array([.2]*102+[.25,.2,.5,.01])
        z = ranks(a,[102,4])
        self.assertEqual(z[:102].sum(),0)
        self.assertEqual(z[102:].tolist(),[3,2,4,1])

    def test_mismatched_inventory(self):
        for n in ([1,1],[3,-2],[],[0]):
            with self.assertRaises(ValueError):
                ranks(np.array([.1]),n)

    def test_quantized(self):
        a = np.r_[[.5]*99,[.411,.4109]]
        self.assertEqual(int(partition(a,[101]).sum()),100)
        self.assertEqual(int(partition(np.around(a,2),[101]).sum()),99)
        self.assertEqual(int(partition(ranks(a,[101]),[101]).sum()),100)

    def test_ties_and_prefixes(self):
        for lengths in itertools.product((1,2),repeat=4):
            vals = np.repeat(np.arange(4),lengths)
            for limits in itertools.combinations_with_replacement([-1.,.5,1.,1.25,2.,3.],3):
                keep = np.ones(len(vals),bool)
                result,edges = compress(vals,keep,np.array(limits))
                required = {tuple(vals>t) for t in limits}
                def possible(arr):
                    return required<={tuple(arr>n)for n in list(arr)+[-1]}
                self.assertTrue(possible(result))
                optimum = min(sum(bits) for bits in itertools.product((0,1),repeat=3)
                              if possible(np.repeat(np.cumsum([0,*bits]),lengths)))
                self.assertEqual(len(edges),optimum)

    def test_relabeling(self):
        # One FP allowed. Changing a reference can create a new eligible prefix.
        a = np.array([.9,.8,.7])
        frozen = [example('p',[.7],[.9,.8])]
        codes,_ = compress(a,np.ones(3,bool),operating(frozen)[3][3:4])
        def accuracy(scores):
            return operating([example('p',[scores[1]],[scores[0],scores[2]])])[0][3]
        self.assertNotEqual(accuracy(a),accuracy(codes))
        self.assertEqual(accuracy(a),accuracy(ranks(a,[3])))
