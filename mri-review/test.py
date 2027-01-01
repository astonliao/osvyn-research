from fractions import Fraction as F
import gzip
import io
import itertools
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import reader
from certificate import (ORDERS, alternatives, evaluate, example, paired_counts, solve)
from measure import assess, summary
from recheck import audit, envelope, oracle
from screen import cosine


def brute(rows):
    n = len(rows)
    lead = sum(r[0] for r in rows)
    if not lead:
        return None,None
    s = 1 if lead>0 else -1
    certified, change = n, n+1
    for mask in itertools.product((0,1),repeat=n):
        options = [r[:1] if v else r for v,r in zip(mask,rows)]
        if all(s*sum(a)>0 for a in itertools.product(*options)):
            certified = min(certified,sum(mask))
        if any(s*sum(a)<=0 for a in itertools.product(*options)):
            change = min(change,n-sum(mask))
    return certified, change if change<=n else None


class Algebra(unittest.TestCase):
    def test_all_small(self):
        for m in itertools.product((F(-1,2),F(0),F(1,3)),repeat=6):
            rows = [m[i:i+2] for i in (0,2,4)]
            proof = solve(rows)
            result = proof["minimum_to_certify"],proof["minimum_to_erase"]
            self.assertEqual(result,brute(rows))
            self.assertEqual(result,envelope(rows))

    def test_no_float_tie(self):
        f = F(1,10**36)
        for s in (1,-1):
            rows = [[F(s),F(s)],[-s+s*f,-s-s*f]]
            cert = solve(rows)
            self.assertEqual(cert["minimum_to_certify"],1)
            self.assertEqual(cert["minimum_to_erase"],1)

    def test_six_way_oracle(self):
        rng = np.random.default_rng(654)
        for _ in range(16):
            data = [rng.integers(0,4,size=(3,25),dtype="u1") for i in range(3)]
            score = alternatives(paired_counts(*data))
            self.assertEqual(score,oracle(*data)[0])
            self.assertEqual(brute(score),envelope(score))

    def test_witness(self):
        x = example()
        report = evaluate(*x)
        self.assertTrue(report["verify"])
        after = evaluate(*x,trusted=report["verify"])
        self.assertTrue(after["certified_now"])
        self.assertEqual(after["minimum_to_certify"],0)
        self.assertFalse(evaluate(*x,trusted=report["verify"][:-1])["certified_now"])
        # Two losses of 1/3 and one gain of 2/3 give a tie, not a strict win.
        exact = oracle(*x)[0]
        self.assertEqual([r[1] for r in exact],[F(-1,3),F(-1,3),F(2,3)])
        swap = evaluate(*x,swap_only=True)
        self.assertEqual(swap["interval"][0],0)
        self.assertEqual(swap["minimum_to_certify"],1)
        self.assertFalse(swap["certified_now"])
        self.assertEqual(brute([v[:2] for v in exact]),(1,3))

    def test_independent_vs_global(self):
        rows = [[F(2,5),F(-1,3)],[F(1,6),F(1,2)]]
        self.assertTrue(min(map(sum,zip(*rows)))>0)
        self.assertLess(solve(rows)["interval"][0],0)

    def test_empty_or_single(self):
        a = np.zeros((1,4),dtype=int)
        for k in (1,2,3):
            y = a.copy()
            y[0,1] = k
            for x,b,ref in ((a,y,a),(a,y,y),(y,y,y)):
                self.assertEqual(alternatives(paired_counts(x,b,ref)),oracle(x,b,ref)[0])
        self.assertEqual(evaluate(a,a,a)["lead"],"tie")

    def test_edit_outside_domain(self):
        a = np.zeros((1,1),dtype="u1")
        b = np.ones_like(a)
        self.assertEqual(evaluate(a,b,a)["lead"],"A")
        self.assertTrue(evaluate(a,b,a)["certified_now"])
        self.assertEqual(evaluate(a,b,b)["lead"],"B")

    def test_refuse_bad(self):
        a,b,r = example()
        for x in (a-10,a+4,a*1.,a[0],a[:0]):
            with self.assertRaises(ValueError):
                evaluate(x,b,r)
        with self.assertRaises(ValueError):
            evaluate(a,b,r,trusted=[55])
        with self.assertRaises(ValueError):
            solve([])

    def test_disjoint(self):
        a,b,r = example()
        base = evaluate(a,b,r)
        inverse = evaluate(b,a,r)
        self.assertEqual(base["interval"],[-x for x in inverse["interval"][::-1]])
        self.assertEqual(inverse["verify"],base["verify"])

    def test_constant_official(self):
        y = (np.arange(12)[None,:]<np.arange(8)[:,None]).astype("u1")
        stats,_ = summary(np.zeros_like(y),y,None)
        self.assertEqual(stats["regions"]["whole"]["empty"],1)
        self.assertEqual(stats["regions"]["whole"]["dice"],.125)
        self.assertEqual(stats["regions"]["enhancing"]["dice"],1.)

    def test_full_audit_and_tamper(self):
        y = (np.arange(20)[None,:]<np.arange(12)[:,None]).astype("u1")
        y[:,1::3] *= 2
        y[:,2::3] *= 3
        a = y.copy()
        a[:,1::3] = 0
        b = y.copy()
        pred = {arm+s:x for arm,x in (("flat",a),("nested",b)) for s in ("","-17","-53")}
        out = assess(pred,y,None)
        proof = {k:evaluate(a,b,y,swap_only=(k=="only_23")) for k in ("any_permutation","only_23")}
        audit(a,b,y,out,proof)
        out["stress"]["only_23"]["minimum_to_certify"] = -1
        with self.assertRaises(ValueError):
            audit(a,b,y,out,proof)


class Inputs(unittest.TestCase):
    def test_similar(self):
        v = np.arange(12,dtype="u1")
        self.assertEqual(cosine(v,2*v),1)
        self.assertLess(cosine(v,v[::-1]),.995)

    def test_grid(self):
        y = np.zeros((155,240,240),dtype="u1")
        y[2,2,2] = 1
        y[152,237,237] = 2
        y[2,2,3] = 3
        header = bytearray(352)
        struct.pack_into("<i",header,0,348)
        struct.pack_into("<5h",header,40,3,240,240,155,1)
        struct.pack_into("<hh",header,70,2,8)
        struct.pack_into("<3f",header,80,1,1,1)
        struct.pack_into("<3f",header,108,352,1,0)
        struct.pack_into("<h",header,254,1)
        struct.pack_into("<12f",header,280,1,0,0,0,0,1,0,0,0,0,1,0)
        header[344:348] = b"n+1\x00"
        raw = gzip.compress(header+y.tobytes(),compresslevel=1)
        sample = reader.decode(raw,False)
        self.assertEqual(sample.sum(),3)
        self.assertEqual(sample[-1,-1,-1],2)
        with self.assertRaises((ValueError,EOFError,gzip.BadGzipFile)):
            reader.decode(raw[:-2],False)
        with self.assertRaises(ValueError):
            reader.decode(raw,True)
        header[254] = 0
        with self.assertRaises(ValueError):
            reader.read_grid(io.BytesIO(header),False)

    def test_catalog(self):
        with self.assertRaises(ValueError):
            reader.catalog(json.dumps({"licence":"Unknown"}))

    def test_failed_cache(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                reader.Cache(Path(d))

    def test_stream(self):
        class Part(io.BytesIO):
            status = 206
            def __init__(self, data, interval, tag):
                super().__init__(data)
                self.headers = {"Content-Range":"bytes "+interval,"ETag":tag}
        with patch.object(reader,"TOTAL",5), patch.object(reader.time,"sleep"):
            with patch.object(reader.urllib.request,"urlopen",side_effect=[
                    Part(b"ab","0-4/5","A"),Part(b"cde","2-4/5","A")]):
                s = reader.Stream()
                self.assertEqual(s.read(9),b"abcde")
                self.assertEqual(s.sha.hexdigest(),reader.digest(b"abcde"))
                self.assertEqual(s.read(1),b"")
            for interval,tag in (("0-4/5","A"),("2-4/5","B")):
                with patch.object(reader.urllib.request,"urlopen",side_effect=[
                        Part(b"ab","0-4/5","A"),Part(b"cde",interval,tag)]):
                    with self.assertRaises(ValueError):
                        reader.Stream().read(5)


if __name__=="__main__":
    unittest.main()
