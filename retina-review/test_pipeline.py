"""Synthetic controls for review, visualizations, split contracts and state integrity."""
import io
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image

import audit
import intake
import pipeline
import pixel
import review
import spatial


def encode(a,codec='PNG',quality=80):
    buf = io.BytesIO()
    Image.fromarray(a).save(buf,codec,quality=quality)
    return buf.getvalue()


class Verification(unittest.TestCase):
    def test_midrank(self):
        self.assertEqual(audit.midrank([.1,.7,.3,.3]),[.125,.875,.5,.5])

    def test_sampler_and_tamper(self):
        rng = np.random.default_rng(827)
        signals = rng.integers(0,8,(94,3))/8
        rows = [dict(dice=rng.random((2,2)).tolist(),ratio_error=rng.random(2)*.16,
                     empty=[False,False],empty_references=0) for _ in signals]
        values = {k:rows for k in ['constrained','plain','constant','side_template','seed41','seed79']}
        reference = review.select(values,signals)
        result = review.summarize(values,signals,reference)
        audit.verify(result,values,signals,True)
        result['queue']['combined']['caught'] += 1
        with self.assertRaisesRegex(ValueError,'selected counts'):
            audit.verify(result,values,signals,True)

    def test_protect_test(self):
        with self.assertRaises(ValueError):
            spatial.table(None,'fit')
        with self.assertRaises(ValueError):
            review.assess(None,'test',None,None)

    def test_window(self):
        a = np.random.default_rng(73).integers(0,100000,(67,83))
        for w in [24,40,56]:
            expected = max(int(a[i:i+w,j:j+w].sum()) for i in range(68-w) for j in range(84-w))
            self.assertEqual(spatial.window_max(a,w),expected)

    def test_derivative(self):
        a = np.random.default_rng(17).integers(256,size=(242,322,3),dtype='uint8')
        self.assertEqual(intake.token(a),intake.fingerprint(encode(a)))
        self.assertEqual(intake.token(pixel.jpeg(a)),intake.fingerprint(encode(a,'JPEG')))
        self.assertNotEqual(intake.token(pixel.jpeg(a)),intake.fingerprint(encode(a,'JPEG',72)))
        with self.assertRaises(ValueError):
            intake.fingerprint(encode(a[1:]))

    def test_ambiguity(self):
        x = {}
        intake.enter(x,'key','example')
        with self.assertRaises(ValueError):
            intake.enter(x,'key','another')

    def test_split(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            index = {}
            for k,key in enumerate(['caseOD','caseOS','otherOD','unknown']):
                a = np.full((242,322,3),k*23,np.uint8)
                (root/f'a{k}').write_bytes(encode(a))
                if k!=3:
                    intake.enter(index,intake.token(a),key)
            path = root/'list.csv'
            def check(rows):
                path.write_text('file,partition\n'+rows)
                return intake.audit(path,index)
            self.assertTrue(check('a0,train\na1,train\na2,test')['passed'])
            self.assertEqual(check('a0,train\na1,test')['people_crossing'],1)
            self.assertEqual(check('a2,test\na2,test')['repeated_eyes'],1)
            self.assertFalse(check('a3,test')['passed'])
            self.assertFalse(check('')['passed'])
            for malformed in ['../a0,test','a0,other','a0,test,extra']:
                with self.assertRaises(ValueError):
                    check(malformed)

    def test_incomplete_cache(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'progress.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'Source member count'):
                pipeline.verify_cache(root)

    def test_corrupt_lock(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in pipeline.LEARNED:
                (root/name).write_bytes(b'abc')
            before = pipeline.lock(root)
            (root/pipeline.LEARNED[0]).write_bytes(b'wrong')
            self.assertNotEqual(before,pipeline.lock(root))


if __name__=='__main__':
    unittest.main(verbosity=2)
