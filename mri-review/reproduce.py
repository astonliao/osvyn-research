"""One command for the original comparison and the independent training-exposure test."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--cache",type=Path)
    args = parser.parse_args()
    p = Path(__file__).resolve().parent
    out = args.output.resolve()
    src = args.cache.resolve() if args.cache else out/"inputs"
    os.umask(0o077)
    for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
        os.environ[k]="1"
    def run(name,*params):
        subprocess.run([sys.executable,"-B","-Werror",str(p/name),*map(str,params)],cwd=p,check=True)
    run("test_exposure.py")
    run("run.py",out,*(["--cache",src] if args.cache else []))
    for phase in ("train","score"):
        run("exposure.py",phase,src,out/"models",out/"exposure")
    if (out/"exposure/scores.json").read_bytes()!=(p/"exposure.json").read_bytes():
        raise ValueError("training-exposure comparison changed")
    print("Eight model fits reproduced including the balanced source exposure comparison.")


if __name__=="__main__":
    main()
