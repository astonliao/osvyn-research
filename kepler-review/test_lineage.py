import csv
from pathlib import Path
import unittest
import lineage


def make(source,parent,example,part,site='A'):
    return dict(zip(lineage.FIELDS,[site,source,example,parent,part]))


class Lineage(unittest.TestCase):
    def test_ancestor(self):
        records = [make('crop','frame','1','test'),make('frame','movie','2','test'),
                   make('movie','movie','3','train')]
        self.assertEqual(lineage.audit(records)['shared']['train_test'],1)
        self.assertFalse(lineage.audit(records[::-1])['passed'])

    def test_cycle(self):
        with self.assertRaises(ValueError):
            lineage.audit([make('a','b','1','train'),make('b','a','2','test')])

    def test_disjoint_sources_same_site(self):
        rows = [make('a','a','1','train'),make('b','b','2','test')]
        self.assertTrue(lineage.audit(rows)['passed'])
        self.assertFalse(lineage.audit(rows,True)['passed'])

    def test_missing_or_inconsistent_parent(self):
        for key in ('','a','bad'):
            records = [make('a','root','1','train'),make('a',key,'2','test')]
            with self.assertRaises(ValueError):
                lineage.audit(records)


if __name__=='__main__':
    unittest.main()
