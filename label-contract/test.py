import copy
import unittest
import audit
import study
import inputs


class Contract(unittest.TestCase):
    def setUp(self):
        self.s, self.x = study.bundle(
            "sentiment", {"0": "bad", "1": "good"}, {"4": "good", "5": "bad"},
            ({"0": "negative", "1": "POSITIVE"}, {"4": "positive", "5": "adverse"}),
            {"bad": ["negative", "adverse"], "good": ["positive"]}, {"0": "5", "1": "4"})

    def result(self):
        return audit.verify(self.s, self.x)

    def reject(self):
        try:
            r = self.result()
        except ValueError:
            return
        self.assertEqual(r["decision"], "hold")
        self.assertFalse(r["routes"])

    def test_translate(self):
        self.assertEqual(audit.translate(self.result(), "transfer", [0, 1, 1]), [5, 4, 4])

    def test_foreign_row(self):
        for val in (False, "0", -1, 1.0, 3):
            with self.assertRaises(ValueError):
                audit.translate(self.result(), "transfer", [0, val])

    def test_translation(self):
        self.x["routes"]["transfer"] = {"0": "4", "1": "5"}
        self.reject()

    def test_dupe(self):
        with self.assertRaises(ValueError):
            inputs.read('{"0":"x","0":"y"}')

    def test_opaque(self):
        self.x["nodes"]["source"]["labels"]["0"] = "LABEL_0"
        self.reject()
        self.s["concepts"]["bad"].append("label_0")
        self.reject()

    def test_unlisted(self):
        self.x["routes"]["unlisted"] = {}
        self.reject()

    def test_alias_collision(self):
        self.s["concepts"]["bad"].append(" POSITIVE ")
        self.reject()

    def test_contradictory_path(self):
        self.s["routes"]["other"] = ["source", "destination"]
        self.x["routes"]["other"] = {"0": "4", "1": "5"}
        self.reject()

    def test_port(self):
        self.s["outputs"]["rating"] = dict(node="destination", event="good")
        self.x["outputs"]["rating"] = dict(task="sentiment", column="4")
        self.assertEqual(self.result()["decision"], "allow")
        self.x["outputs"]["rating"]["column"] = "5"
        self.reject()
        self.x["outputs"]["rating"] = dict(task="risk", column="4")
        self.reject()

    def test_disconnected(self):
        for obj in (self.s, self.x):
            obj["nodes"]["unused"] = copy.deepcopy(obj["nodes"]["source"])
        self.reject()

    def test_malformed(self):
        for k in ["01", "-1", "1.0", "١", "", "0 "]:
            with self.assertRaises(ValueError):
                audit.code(k)

    def test_bad_description(self):
        with self.assertRaises(ValueError):
            inputs.description("0: Is a nodule 1: Is a nodule 1: Is not a nodule")

    def test_alias(self):
        c = study.controls(self.s, self.x)
        self.assertFalse(c["normalized"])
        self.assertTrue(c["graph"] and c["all_fixed"])

    def test_no_evidence(self):
        self.x["nodes"]["source"]["labels"].pop("0")
        self.reject()

    def test_known_weakness(self):
        self.assertEqual(self.result()["decision"], "allow")
        self.s["task"] = "different"
        self.reject()
        for node in self.x["nodes"].values():
            node["task"] = "different"
        self.assertEqual(self.result()["decision"], "allow")


if __name__ == "__main__":
    unittest.main()
