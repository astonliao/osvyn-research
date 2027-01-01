import json
from pathlib import Path
import unittest
from stress import audit


class External(unittest.TestCase):
    def setUp(self):
        self.rows = json.loads(Path(__file__).with_name('stress-example.json').read_text())

    def test_empty_record_decides(self):
        base,one = audit(self.rows,1)
        self.assertEqual(base['lead']['minimum'],2)
        self.assertEqual(one['lead']['minimum'],-1)
        self.assertEqual(one['lead']['example'],dict(first=3,second=4,references=4))

    def test_unequal_references(self):
        self.rows[0][0]['best'].append(None)
        with self.assertRaises(ValueError):
            audit(self.rows,1)

    def test_bad_score(self):
        for s in [True,'0.2',float('nan'),float('inf')]:
            self.rows[0][0]['best'][0] = s
            with self.assertRaises(ValueError):
                audit(self.rows,1)

    def test_tie_at_pivot(self):
        row = [[{'best':[0.5],'false':[0.5,0.5]},{'best':[0.51],'false':[0.5,0.5]}]]
        self.assertEqual(audit(row,0)[0]['lead']['minimum'],-1)

