import unittest
from audit import load
import certificate
from cover import check, ROOT


class Probe(unittest.TestCase):
    def setUp(self):
        self.rows = load(ROOT / "expected.json")

    def test_loss(self):
        keys = sorted({r[0] for r in self.rows})
        self.assertEqual(len(keys), 40)
        for i in keys:
            self.assertEqual(check(self.rows, [r for r in self.rows if r[0] != i])["missing"], [i])
        with self.assertRaises(ValueError):
            check(self.rows, [r for r in self.rows if r[0] not in keys[:2]])

    def test_drop_one(self):
        i = next(i for i, r in enumerate(self.rows[:-1]) if r[0] == self.rows[i+1][0])
        with self.assertRaises(ValueError):
            check(self.rows, self.rows[:i]+self.rows[i+1:])

    def test_order(self):
        self.assertEqual(check(self.rows, self.rows[::-1])["verified"], 595)

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            check(self.rows, self.rows + [self.rows[0]])

    def test_swap(self):
        for k in sorted({r[2] for r in self.rows}):
            bad = [[i, a, v if v != k else 1+(k == 1)] for i, a, v in self.rows]
            with self.assertRaises(ValueError):
                check(self.rows, bad)

    def test_integers(self):
        for k in (True, 1.0, "1"):
            bad = [[i, a, v if v != 1 else k] for i, a, v in self.rows]
            with self.assertRaises(ValueError):
                check(self.rows, bad)

    def test_bound(self):
        rows = {1: {"a", "b"}, 2: {"c"}}
        prices = [1, 1, 1, 1]
        self.assertEqual(certificate.prove(prices, rows, ["a", "b", "c"], 1, 2), 1)
        with self.assertRaises(ValueError):
            certificate.prove(prices, rows, ["a", "b", "c"], 1, 3)
        with self.assertRaises(ValueError):
            certificate.prove([1, prices, [0, 0, 0, 0]], rows, ["a", "b", "c"], 1, 2)

    def test_branch(self):
        p = [1, 1, 1, 1]
        with self.assertRaises(ValueError):
            certificate.prove([1, p, [1, p, p]], {1: {"a", "b", "c"}}, list("abc"), 1, 1)


if __name__ == "__main__":
    unittest.main()
