import unittest
import numpy as np
from matching import audit_scan,verify_sample,cap_mask,classify,score_groups


class Matching(unittest.TestCase):
    def test_partial_tie(self):
        p = np.array([.9]*99+[.8,.8,.1])
        self.assertEqual(int(cap_mask(p).sum()),99)
        self.assertEqual(int(cap_mask(p[:100]).sum()),100)
        self.assertEqual(int(cap_mask(np.ones(101)).sum()),0)

    def test_excluded(self):
        pts = np.array([[1,1,1],[2,1,1],[6,1,1]])
        empty = np.empty((0,4))
        ref = (empty,np.array([[1,1,1,-1]]))
        self.assertEqual(classify(pts,ref)[1].tolist(),[False,False,True])
        self.assertEqual(classify(pts,ref,1)[1].tolist(),[False,True,True])

    def test_borders(self):
        pts = np.array([[0.,0.,0.],[1.,0.,0.],[.5,0,0]])
        ref = (np.array([[0.,0.,0.,2.]]),np.empty((0,4)))
        mat,fp = classify(pts,ref)
        self.assertEqual(mat[:,0].tolist(),[True,False,True])
        values,errors = score_groups(np.array([.6,.7,.8]),mat,fp,np.ones(3,dtype=bool))
        self.assertEqual(values.tolist(),[.8])
        self.assertEqual(errors.tolist(),[.7])

    def test_duplicate(self):
        pts = np.zeros((1,3))
        ref = (np.array([[0.,0.,0.,2.],[0.,.7,0.,2.]]),np.array([[0.,0.,0.,4.]]))
        mat,fp = classify(pts,ref)
        self.assertEqual(mat.tolist(),[[True,True]])
        self.assertFalse(fp[0])

    def test_independent(self):
        rng = np.random.default_rng(10)
        for n in range(1,129):
            ref = (rng.uniform(.1,1,(n%6,4)),rng.uniform(.1,1,(n%4,4)))
            data = rng.random((n,4))
            data[:,3] = data[:,3].round(1)
            r = audit_scan(data,ref)
            self.assertEqual(verify_sample(data,ref),tuple(r[k] for k in
                ('false','capped_false','detected','capped_detections')))
