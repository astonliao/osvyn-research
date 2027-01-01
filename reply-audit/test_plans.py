from pathlib import Path
import json
import os
import unittest
import chess
from bridge import client
from certificate import validate,load,request,unique
from probe import select,two
from evaluate import boot
from plans import shortest

class Verify(unittest.TestCase):
    def setUp(self):
        x=load(Path(__file__).with_name('example.json'))
        self.plan=x['plan']
        self.fen=x['fen']

    def test_example(self):
        result=validate(self.fen,self.plan)
        self.assertEqual(result,dict(instructions=5,mates=3))
        self.assertEqual(shortest(self.fen,'g5f6'),5)

    def test_line(self):
        line={k:v for k,v in self.plan.items() if not k or k.startswith('g5f6f8f6')}
        with self.assertRaisesRegex(ValueError,'missing attack'):
            validate(self.fen,line)

    def test_every_omission(self):
        for missing in self.plan:
            bad=self.plan.copy()
            del bad[missing]
            with self.assertRaises(ValueError):
                validate(self.fen,bad)

    def test_unrelated(self):
        with self.assertRaisesRegex(ValueError,'unused instructions'):
            validate(self.fen,dict(self.plan,additional='g5f6'))

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            unique([('','g5f6'),('','g5f6')])

    def test_wrong(self):
        for key in self.plan:
            with self.assertRaises(ValueError):
                validate(self.fen,{**self.plan,key:'0000'})

    def test_kingless(self):
        with self.assertRaises(ValueError):
            validate('8/8/8/8/8/8/8/8 w - - 0 1',{})

    def test_nonmate(self):
        with self.assertRaisesRegex(ValueError,'unresolved defense'):
            validate(chess.STARTING_FEN,{'':'g1f3','g1f3a7a5':'e2e4','g1f3a7a5e2e4a5a4':'e4e5'})

    def test_no_forced_mate(self):
        self.assertIsNone(two('7k/8/8/8/8/8/8/3K4 w - - 0 1'))

    def test_alternatives(self):
        self.assertEqual(select({'x':{}},'x'),[None]*3)
        x={'x':{},'b':dict(n=3,checks=0),'c':dict(n=1,checks=1),'a':dict(n=2,checks=2)}
        self.assertEqual(select(x,'x'),['a','c','b'])

    def test_cluster(self):
        self.assertEqual(boot(['a','a'],[[3,1],[-3,2]]),[[0.,0.],[.5,.5]])

    def test_binary(self):
        with client(os.environ['PLAN']) as player:
            for mode in range(5):
                x=request(player.worker,mode,self.fen,2)
                self.assertEqual((x['status'],x['visits'],x['plan']),(0,2,{}))
            x=request(player.worker,3,self.fen,4096)
            self.assertEqual(x['status'],1)
            self.assertEqual(validate(self.fen,x['plan'])['mates'],3)

