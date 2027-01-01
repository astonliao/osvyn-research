"""Replay both studies and independently check integer certificates."""
import subprocess
import sys
import certificate
import cover
from audit import load, require

root = cover.ROOT
if __name__ == "__main__":
    for script, args in [("importer.py", ["--demo"]), ("test_cover.py", []), ("run.py", [])]:
        subprocess.run([sys.executable, "-B", "-Werror", script, *args], cwd=root, check=True)
    rows, objects = cover.source()
    certificate.check(rows)
    witness = load(root / "witness.json")
    probe, expected = cover.probe(objects, set(witness["2"]["images"]), cover.counts(rows, rows))
    require(probe == load(root / "probe.json") and expected == load(root / "expected.json"),
            "probe source mismatch")
    require(cover.experiment(rows, objects, witness) == load(root / "coverage.json"), "coverage changed")
    print("Coverage, all 595 records, single losses and 252800 substitution cases verified.")
