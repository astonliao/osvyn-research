import itertools
from pathlib import Path
import tempfile
import unittest
import numpy as np
import bounds
import measure
import pipeline
import source


def paired_exhaustive(a, b, table):
    vals = []
    for bits in itertools.product(*table):
        scores = []
        for v in (a, b):
            den = sum(v)+sum(bits)
            if not den:
                break
            scores.append(2*sum(u*t for u, t in zip(v, bits))/den)
        if len(scores) == 2:
            vals.append(scores[0]-scores[1])
    return [min(vals), max(vals)] if vals else None


class Sharp(unittest.TestCase):
    def test_exhaustive(self):
        # Every possible pair of three-pixel binary outputs and nonempty allowed sets.
        all_preds = list(itertools.product(range(2), repeat=3))
        for a, b in itertools.product(all_preds, repeat=2):
            for choices in itertools.product([(0,), (1,), (0, 1)], repeat=3):
                votes = np.array([[t[0], t[-1]] for t in choices], dtype="u1").T
                result = bounds.audit(np.uint8(a), np.uint8(b), votes, 2)[1]
                expect = paired_exhaustive(a, b, choices)
                if expect is None:
                    self.assertIsNone(result["endpoints"])
                else:
                    self.assertAlmostEqual(result["endpoints"][0][0], expect[0])
                    self.assertAlmostEqual(result["endpoints"][1][0], expect[1])

    def test_independent_bounds(self):
        q = np.uint8([1, 0, 1])
        x = bounds.audit(q, q, np.uint8([[1, 0, 1], [0, 1, 1]]), 2)[1]
        self.assertTrue(x["independent"][1] > 0)
        self.assertEqual([r[0] for r in x["endpoints"]], [0, 0])

    def test_shared_flip(self):
        a, b = np.uint8([0, 1, 1, 0]), np.uint8([0, 0, 1, 1])
        q = bounds.audit(a, b, np.stack([a, b]), 2)
        for k in q:
            self.assertEqual([r[0] for r in k["endpoints"]], [-.5, .5])

    def test_no_votes(self):
        a = np.uint8([1, 1])
        scores = bounds.audit(a, a, np.uint8([[255, 255]]), 2)
        self.assertTrue(all(not v["endpoints"] for v in scores))

    def test_incorrect(self):
        for v in (np.array([[1, 0]]), np.uint8([[2, 0]]), np.uint8([[1]])):
            with self.assertRaises(ValueError):
                bounds.audit(np.uint8([0, 0]), np.uint8([1, 1]), v, 2)

    def test_chunks(self):
        a = np.tile(np.uint8([0, 1]), 18000)
        x = bounds.audit(a, 1-a, np.stack([a, 1-a]), 2)[0]
        self.assertEqual([r[0] for r in x["endpoints"]], [-1, 1])

    def test_multi(self):
        bits = bounds.allowed(np.uint8([[255, 1, 2, 1], [255, 1, 1, 3]]), 4)
        self.assertEqual(bits.tolist(), [0, 2, 6, 10])


class Evaluation(unittest.TestCase):
    def test_void(self):
        r = measure.summary(measure.matrices(np.uint8([[255, 0, 1, 0]]), np.uint8([[1, 0, 0, 2]])))
        self.assertEqual(r["dice"], [.5, 0., 0., None])
        self.assertEqual(r["pixels"], 3)

    def test_empty(self):
        s = measure.support(np.uint8([[255]]), {"x": np.uint8([[0]])})
        self.assertIsNone(s["models"]["x"]["macro"])
        self.assertEqual(s["models"]["x"]["empty"], 1)

    def test_intersection(self):
        a = np.uint8([[255, 1, 0, 1]])
        b = np.uint8([[1, 255, 1, 1]])
        z = measure.shift(a, b, {"x": np.uint8([[0, 0, 0, 1]])})
        self.assertEqual([z[k] for k in ["lost", "new", "changed", "common"]], [1, 1, 1, 2])
        self.assertNotEqual(*z["shared"])

    def test_group(self):
        x = measure.resamples([("a", 1), ("a", 1), ("a", 2), ("b", 1)])
        self.assertTrue(np.all(x[:, 0] == x[:, 1]))
        self.assertTrue(np.all(x[:, 0]+x[:, 2] == 2))
        self.assertTrue(np.all(x[:, 3] == 1))

    def test_missing(self):
        with self.assertRaises(ValueError):
            source.windows([1], 2)

    def test_overlap(self):
        with tempfile.TemporaryDirectory() as p:
            with self.assertRaises(ValueError):
                pipeline.develop(Path(p), Path(p))

    def test_lock(self):
        with tempfile.TemporaryDirectory() as p:
            root = Path(p)
            (root/"development.json").write_text("{}")
            (root/"lock.json").write_text("{}")
            with self.assertRaises(ValueError):
                pipeline.evaluate(root, root)


class Model(unittest.TestCase):
    def test_constant(self):
        import network as n
        n.setup()
        x = n.channels(np.zeros((2, 16, 16), dtype="u1"), "local", (0, 1))
        self.assertEqual(x.abs().sum().item(), 0)

    def test_model(self):
        import network as n
        n.setup()
        n.torch.manual_seed(13)
        m = n.Terrain()
        a = n.torch.randn(2, 2, 32, 32)
        y = m(a)
        self.assertEqual(tuple(y.shape), (2, 4, 32, 32))
        y.mean().backward()
        self.assertTrue(all(p.grad is not None for p in m.parameters()))
        with tempfile.TemporaryDirectory() as p:
            dest = Path(p)/"unit.npz"
            n.save(m, dest)
            self.assertTrue(n.torch.equal(n.restore(dest, n.fingerprint(m))(a), y))
            with self.assertRaises(ValueError):
                n.restore(dest, "unknown")


if __name__ == "__main__":
    unittest.main()
