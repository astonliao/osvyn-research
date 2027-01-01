"""One-command replay with all public sources or the included offline example."""
from pathlib import Path
import json
import subprocess
import sys
import audit
import study


def main():
    root = Path(__file__).resolve().parent
    if not __debug__:
        raise SystemExit("Run without optimization.")
    subprocess.run([sys.executable, "-B", "-Werror", "test.py"], cwd=root, check=True)
    if sys.argv[1:] == ["--example"]:
        for key, code in [("account", 0), ("changed", 2)]:
            run = subprocess.run([sys.executable, "-B", "audit.py", "trust.json", key + ".json",
                                  "--translate", "transfer", "ids.json"], cwd=root,
                                 capture_output=True, text=True)
            result = json.loads(run.stdout)
            if run.returncode != code or result.get("translated") != (None if code else [5, 4, 4]):
                raise ValueError("unexpected example outcome")
            print(key, run.stdout.strip())
        return
    if sys.argv[1:]:
        raise SystemExit("Usage: python3.11 -B run.py [--example]")
    result = study.evaluate()
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    if result != audit.load(root / "reference.json"):
        raise SystemExit("Result or source changed. Inspect before use.")
    print("All source checks, comparisons and counts match.")


if __name__ == "__main__":
    main()
