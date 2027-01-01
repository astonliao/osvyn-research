"""Repeat the locked comparison followed by the full-resolution investigation."""
import os
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = "1"
    base = Path(__file__).resolve().parent
    out = Path(sys.argv[1]).resolve()
    cache = Path(sys.argv[2]).resolve() if len(sys.argv) == 3 else out / "inputs"
    subprocess.run([sys.executable, "-B", "-Werror", str(base/"run.py"), str(out), "--cache", str(cache)], check=True)
    import pipeline
    import native
    report = native.run(cache, out/"models")
    pipeline.write(out/"native.json", report)
    if report != pipeline.read(base/"native.json"):
        raise ValueError("native reconstruction changed")
    print("Verified full-resolution comparison of 1171 annotation files.")
