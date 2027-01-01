from pathlib import Path
import unittest
import chess
from repair import complete
from certificate import validate,load
from train import read
from bound import minimum_cost


class Completion(unittest.TestCase):
    def setUp(self):
        self.doc=read(Path(__file__).with_name('line.json'))

    def test_attacks_pinned(self):
        plan=complete(**self.doc)
        fen,line=self.doc['fen'],self.doc['line']
        self.assertEqual(validate(fen,plan),dict(instructions=5,mates=3))
        self.assertEqual(minimum_cost(fen,line[0]),(5,7))
        for j in (0,2,4):
            self.assertEqual(plan[''.join(line[:j])],line[j])

    def test_unforced(self):
        b=chess.Board()
        b.push_uci('a2a3')
        with self.assertRaisesRegex(ValueError,'after '):
            complete(b.fen(),'e7e5 f2f3 b8c6 g2g4 d8h4'.split())

    def test_wrong_length(self):
        with self.assertRaisesRegex(ValueError,'five UCI'):
            complete(self.doc['fen'],self.doc['line'][:-1])

    def test_illegal(self):
        line=list(self.doc['line'])
        line[1]='0000'
        with self.assertRaisesRegex(ValueError,'illegal'):
            complete(self.doc['fen'],line)

    def test_no_mate(self):
        with self.assertRaisesRegex(ValueError,'must end'):
            complete(chess.STARTING_FEN,'e2e4 e7e5 g1f3 b8c6 f1b5'.split())

