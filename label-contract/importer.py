"""Offline replay and acceptance test for a compact to sparse class converter."""
import json
import sys
from audit import load
from cover import ROOT, check


def main(args):
    expected = load(ROOT / "expected.json")
    original = load(ROOT / "probe.json")
    if args == ["--demo"]:
        try:
            check(expected, [[i, j, k+1] for i, j, k in original])
        except ValueError:
            print("Held the plus-one conversion")
        else:
            raise RuntimeError("wrong answers accepted")
        codes = sorted({r[2] for r in expected})
        print("Known codebook", check(expected, [[i, j, codes[k]] for i, j, k in original]))
        return
    if len(args) != 1:
        raise ValueError("usage: importer.py result.json")
    print(json.dumps(check(expected, load(args[0]))))


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (ValueError, OSError, TypeError, IndexError, KeyError, RecursionError):
        print("Hold. Expected the complete 595-row conversion or at most one whole image missing.",
              file=sys.stderr)
        sys.exit(2)
