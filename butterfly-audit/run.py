"""Regenerate the empirical audit. Never reuse prior outputs or model weights."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import argparse
import json
import sys

import source
import diffusion
import audit
import independent
import view

HERE = Path(__file__).resolve().parent


def main(cache,work,offline=False):
    if work.exists():
        raise ValueError('choose a new output directory')
    if not offline:
        source.confirm()
    print('Verified images',len(source.images(cache,not offline)),flush=True)
    diffusion.train(cache,work)
    for phase in ('dev','test'):
        audit.evaluate(cache,work,phase)
        independent.audit(cache,work,phase)
    view.example(cache,work)
    for name in ('fit.json','dev.json','test.json'):
        if (work/name).read_bytes() != (HERE/name).read_bytes():
            raise ValueError('strict reference drift, inspect '+name+' locally')
    result = json.loads((work/'test.json').read_text())['structure']
    print('Correct reviews', {arm:{k:r['correct'] for k,r in result[arm]['methods'].items()}
                              for arm in ('base','all')})
    print('Crosswalk certificate',result['all']['proof'])
    print('Both models, all edits, ratios, disclosures and comparisons match')
    print('Inspect',work/'inspect.html')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('cache',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--offline',action='store_true',help='Use only the pinned, previously verified cache')
    args = p.parse_args()
    main(args.cache,args.output,args.offline)
