"""One-command replay in an empty local output directory."""
import argparse
from pathlib import Path
import subprocess
import sys
import os

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cache", type=Path, help="verified download cache, never a previous fit")
    args = parser.parse_args()
    folder = args.folder.resolve()
    cache = args.cache.resolve() if args.cache else folder / "inputs"
    if folder.exists() and any(folder.iterdir()):
        raise ValueError("choose a new empty output directory")
    folder.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[k] = "1"
        os.environ[k] = "1"
    def call(script, *params):
        subprocess.run([sys.executable, "-B", "-Werror", str(ROOT/script), *params], cwd=ROOT,
                       env=env, check=True)
    call("test.py")
    import pipeline
    import source
    import viewer
    import recheck
    pipeline.environment()
    reference = pipeline.read(ROOT/"reference.json")
    fitted = folder / "models"
    for stage, report in [("develop", "development"), ("evaluate", "test")]:
        call("pipeline.py", stage, str(cache), str(fitted))
        actual = pipeline.read(fitted/(report+".json"))
        source.require(actual == reference[report], report+" differs. Check platform, source and runtime.")
        print("Exact agreement", report, flush=True)
    result = recheck.verify(cache, fitted)
    viewer.build(folder/"view.html", reference["test"], *result)
    print("Verified all six fits, locked scores, vote limits and viewer.")


if __name__ == "__main__":
    main()
