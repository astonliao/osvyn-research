"""Small exhaustive positions and position-key regressions. Compile before testing."""
import random
import os
import unittest
import chess
from source import key,groups
from bridge import client
from train import new_game,mates


def setup():
    return chess.Board('7k/8/5KQ1/8/8/8/8/8 w - - 0 1')


class Cases(unittest.TestCase):
    def test_mirror(self):
        b=setup()
        self.assertEqual(key(b),key(b.mirror()))
        self.assertEqual(key(b),key(b.transform(chess.flip_horizontal)))

    def test_castle(self):
        b=chess.Board()
        a=key(b)
        b.castling_rights=0
        self.assertNotEqual(a,key(b))

    def test_ep(self):
        b=chess.Board()
        for u in 'e2e4 a7a6 e4e5 d7d5'.split():
            b.push_uci(u)
        a=key(b)
        b.ep_square=None
        self.assertNotEqual(key(b),a)

    def test_transitive(self):
        rows=[dict(opening=x,keys=y) for x,y in [('x','ab'),('y','cd'),('w','bc'),('z','f')]]
        self.assertEqual(groups(rows),2)
        self.assertEqual(len({r['group'] for r in rows[:3]}),1)

    def test_rejected(self):
        with self.assertRaises(ValueError):
            new_game(setup(),1,[])
        with self.assertRaises(ValueError):
            new_game(setup(),3,['g6a1'])

    def test_terminal(self):
        self.assertEqual(new_game(setup(),1,['g6g7'])[0],1)
        self.assertEqual(new_game(chess.Board(),1,[])[0],-1)


class Cpp(unittest.TestCase):
    def setUp(self):
        manager=client(os.environ['PLAYER'])
        self.engine=manager.__enter__()
        self.addCleanup(manager.__exit__,None,None,None)

    def test_check_and_mate(self):
        b=setup()
        for mode in range(5):
            for h in [1,3,5]:
                u,stats=self.engine.choose(b,mode,h)
                self.assertIn(u,mates(b))
                self.assertEqual(stats['visits'],1)
            self.assertEqual(self.engine.choose(b,mode,2)[1]['proof'],-1)

    def test_stalemate(self):
        b=chess.Board('7k/5Q2/6K1/8/8/8/8/8 b - - 0 1')
        self.assertTrue(b.is_stalemate())
        for h in range(1,6):
            self.assertEqual(self.engine.choose(b,1,h)[1]['proof'],-1)

    def test_mated(self):
        b=setup()
        b.push_uci('g6g7')
        self.assertEqual(self.engine.choose(b,2,2)[1]['proof'],1)

    def test_budget(self):
        for mode in range(5):
            for cap in [2,16,96]:
                action,result=self.engine.choose(chess.Board(),mode,5,cap)
                self.assertEqual(result['visits'],cap)
                self.assertIn(action,self.engine.legal(chess.Board()))

    def test_specials(self):
        for fen,move in [('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1','e1g1'),
                         ('7k/P7/8/8/8/8/7K/8 w - - 0 1','a7a8n'),
                         ('7k/8/8/3pP3/8/8/6K1/8 w - d6 0 1','e5d6')]:
            self.assertIn(move,self.engine.legal(chess.Board(fen)))

    def test_random(self):
        rng=random.Random(9439)
        b=chess.Board()
        for i in range(240):
            legal=self.engine.legal(b)
            if not legal:
                b=chess.Board()
                continue
            self.engine.choose(b,i%5,3,16)
            b.push_uci(rng.choice(legal))

