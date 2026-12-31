"""Artificial geometry, queue and file checks. No reference pixels or patient records here."""
from collections import deque
import io
import unittest
from pathlib import Path
import zipfile
import numpy as np
from PIL import Image
import archive
import measure
import review
import provenance
import pixel


class Checks(unittest.TestCase):
    def test_diagonal_and_touching(self):
        a = np.zeros((5,6),bool)
        a[0,0:2] = True
        a[1,2:4] = True
        a[2,3] = True
        self.assertEqual(review.largest(a).sum(),3)
        a[1,1] = True
        self.assertEqual(review.largest(a).sum(),6)

    def test_against_flood_fill(self):
        rng = np.random.default_rng(46)
        for _ in range(120):
            a = rng.random((11,13))<rng.uniform(0,1)
            pools = []
            seen = set()
            for p in zip(*np.where(a)):
                if p in seen:
                    continue
                current = {p}
                todo = [p]
                while todo:
                    y,x = todo.pop()
                    for i,j in [(y+1,x),(y-1,x),(y,x+1),(y,x-1)]:
                        if 0<=i<a.shape[0] and 0<=j<a.shape[1] and a[i,j] and (i,j) not in current:
                            current.add((i,j))
                            todo.append((i,j))
                pools.append(current)
                seen.update(current)
            best = max(pools,key=len,default=set())
            self.assertEqual(set(zip(*np.where(review.largest(a)))),best)

    def test_xy_polygon(self):
        out = measure.polygon([(8,16),(40,16),(40,32),(8,32)])
        x = np.zeros_like(out)
        x[2:4,1:5] = True
        self.assertTrue(np.array_equal(x,out))

    def test_concave_polygon(self):
        points = [(21,20),(107,26),(49,43),(101,81),(93,94),(12,85)]
        out = measure.polygon(points)
        for i in range(16):
            for j in range(16):
                x,y = j*8+4,i*8+4
                inside = False
                for (a,b),(c,d) in zip(points,points[1:]+points[:1]):
                    if (b>y)!=(d>y) and (x-a)<(y-b)*(c-a)/(d-b):
                        inside = not inside
                self.assertEqual(inside,out[i,j])

    def test_empty(self):
        blank = np.zeros((10,10),bool)
        self.assertEqual(measure.dice(blank,blank),1.)
        self.assertEqual(measure.dice(blank,~blank),0.)
        self.assertIsNone(measure.ratio([blank,~blank]))
        self.assertEqual(measure.delta(None,None),1.)

    def test_heights_and_nesting(self):
        p = np.zeros((2,20,30))
        p[0,4:14,4:15] = .6
        p[1,5:10,4:19] = .9
        m = review.hard(p,[.5,.5])
        self.assertEqual(measure.ratio(m),.5)
        self.assertEqual(int(m[1].sum()),55)
        self.assertFalse((m[1] & ~m[0]).any())

    def test_ranks(self):
        self.assertTrue(np.array_equal(review.ranks(np.array([0,5,5,1])),[.125,.75,.75,.375]))
        x = np.zeros((8,3))
        x[1] = 1
        observed = review.queues(x,np.array([2,1,0,0]),np.arange(4))
        self.assertEqual(observed['combined'],2)
        self.assertEqual(observed['uniform'],.75)

    def test_zero_flag_draws(self):
        shape = np.zeros((2,12,12),bool)
        shape[:,2:7,3:6] = True
        metric = review.metrics(shape,[shape,shape])
        report = review.summarize({k:[metric]*8 for k in ['constrained','plain','constant']},
                                  np.zeros((8,3)),'uniform')
        self.assertEqual(report['zero_flag_draws'],2000)
        self.assertFalse(report['gates']['queue'])

    def test_marked_feature(self):
        a = np.full((40,40,3),[140,99,68],dtype='uint8')
        b = a.copy()
        b[10:20,10:20] = [160,38,130]
        self.assertGreater(pixel.score(b)['purple'],pixel.score(a)['purple'])
        self.assertEqual(pixel.jpeg(b).shape,b.shape)

    def test_inventory_rejects_wrong_dir(self):
        class Example:
            def infolist(self):
                return [zipfile.ZipInfo('ImagesWithContours/RET123OD.jpg')]
        with self.assertRaises(ValueError):
            archive.inventory(Example())

    def test_grouping(self):
        for i in range(1,250):
            self.assertEqual(measure.group('RET%03dOS'%i),measure.group('RET%03dOD'%i))

    def test_geometry_guard(self):
        b = io.BytesIO()
        Image.new('RGB',(31,35)).save(b,format='JPEG')
        with self.assertRaises(ValueError):
            archive.convert('fixture.raw',b.getvalue())
        with self.assertRaises(ValueError):
            archive.convert('fixture.cup1',b'0 1\n8 9\n99999 3\n')


if __name__=='__main__':
    unittest.main(verbosity=2)
