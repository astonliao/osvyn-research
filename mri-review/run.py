"""Reproduce the locked experiment from the archive or a verified input cache."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--cache",type=Path,help="local input cache produced by this release")
    args = parser.parse_args()
    out = args.output.resolve()
    cache = args.cache.resolve() if args.cache else out/"inputs"
    if out.exists() and any(out.iterdir()):
        raise ValueError("use an empty or new private folder")
    os.umask(0o077)
    out.mkdir(mode=0o700,parents=True,exist_ok=True)
    for line in (HERE/"requirements.txt").read_text().splitlines():
        key,version = line.split("==")
        if importlib.metadata.version(key)!=version:
            raise ValueError("check installed version of "+key)
    for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"

    def call(script,*inputs):
        subprocess.run([sys.executable,"-B","-Werror",str(HERE/script),*map(str,inputs)],cwd=HERE,check=True)

    call("test.py")
    call("test_extra.py")
    call("test_groups.py")
    call("certificate.py","--example")
    if not args.cache:
        from reader import fetch
        print("Verifying archive in memory. Only reduced data retained.",flush=True)
        fetch(cache)
    for stage in ("screen","fit","development","test","diagnostic"):
        action = "fresh" if stage=="screen" and not args.cache else stage
        call("pipeline.py",action,cache,out/"models")
        reference = HERE/("screen.json" if stage=="screen" else stage+".json")
        from aggregate import check
        check(stage,out/"models"/(stage+".json"),reference)
        print("Matched",stage,flush=True)
    call("lab.py",out/"models/test.json",out/"lab.html")
    if (out/"lab.html").read_bytes()!=(HERE/"lab.html").read_bytes():
        raise ValueError("different display aggregates")
    print("All four fits, case decisions, stress tests and import policies reproduced.")


if __name__=="__main__":
    main()
