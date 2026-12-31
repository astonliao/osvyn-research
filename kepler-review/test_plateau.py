import math
from pathlib import Path
import tempfile
import unittest

import plateau


class Checks(unittest.TestCase):
    def test_offline(self):
        x = plateau.demo()
        self.assertEqual(x['mean']['at_maximum'],208)
        self.assertEqual(x['simultaneous_maxima'],[1305,42,19,208])

    def test_hidden_by_third_member(self):
        x = plateau.inspect('abc',[(.5,.7,k/10) for k in range(10)])
        self.assertEqual(x['mean']['largest'],1)
        self.assertEqual(x['without']['c']['largest'],10)
        self.assertEqual(x['simultaneous_maxima'],[0,0,9,1])

    def test_cancellation(self):
        x = plateau.inspect('ab',[(0.,1.),(1.,0.)])
        self.assertEqual(x['simultaneous_maxima'],[0,2,0])
        self.assertEqual(x['mean']['largest'],2)

    def test_no_rounding(self):
        x = plateau.inspect('ab',[(.5,.5),(math.nextafter(.5,1.),.5)])
        self.assertEqual(x['members']['a']['largest'],1)

    def test_bad_inputs(self):
        for names,rows in [('a',[[1],[2]]),('aa',[]),('ab',[]),('ab',[[1,0]]),
                           ('ab',[[1,0],[2,0]]),('ab',[[0,0],[0,math.nan]]),('ab',[[1,0],[1]])]:
            with self.assertRaises(ValueError):
                plateau.inspect(names,rows)

    def test_csv(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d,'p.csv')
            f.write_text(' a, b\n0,.6\n1,.6\n')
            self.assertEqual(plateau.read_csv(f)['members']['b']['largest'],2)
            f.write_text('a, a\n0,.6\n1,.6\n')
            with self.assertRaises(ValueError):
                plateau.read_csv(f)


if __name__=='__main__':
    unittest.main()
