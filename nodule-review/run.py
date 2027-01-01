"""Make a new private workspace, check authoritative inputs, and reproduce the research reports."""
from argparse import ArgumentParser
import os
for _k in ('VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[_k] = '1'
from pathlib import Path
import subprocess
import sys
from intake import check,acquire
import numpy as np
import scans,matching,learner,evaluate,verify

HERE = Path(__file__).resolve().parent


def compare(p):
    check(p.read_bytes()==(HERE/p.name).read_bytes(),'report drift: '+p.name)
    print('Exact output',p.name,flush=True)


def rerun(area,source):
    os.umask(0o077)
    check(sys.version_info[:3]==(3,9,6) and np.__version__=='2.0.2','check environment')
    check(not area.exists(),'choose a new output directory')
    area.mkdir(parents=True)
    subprocess.run([sys.executable,'-B','-Werror','-m','unittest','-v'],cwd=HERE,check=True)
    cache,blocks = source/'input',source/'blocks'
    acquire(cache)
    matching.demo(cache,area/'coverage.json')
    compare(area/'coverage.json')
    for i in range(4):
        sub = blocks/str(i)
        if not (sub/'receipt.json').exists():
            scans.stream(i,cache,sub)
    scans.save(area/'inputs.json',verify.audit(cache,blocks))
    compare(area/'inputs.json')
    work = area/'models'
    learner.train(cache,blocks,work)
    for key in ('train','development'):
        compare(work/(key+'.json'))
    evaluate.held(cache,blocks,work)
    for key in ('test','encoding'):
        compare(work/(key+'.json'))
    print('Replayed all six aggregate reports including nine forests, three views and strict caps.')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--source',type=Path,help='private extracted source directory with input and blocks')
    args = p.parse_args()
    rerun(args.output.resolve(),(args.source or args.output/'source').resolve())
