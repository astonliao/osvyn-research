"""One-command source, fit, evaluation, sensitivity and evidence replay."""
from argparse import ArgumentParser
from pathlib import Path
import shutil
import subprocess
import sys
from archive import Trials,check,fetch,sha
import arrival,benchmark,census,certificate,geometry,retiming,view

HERE = Path(__file__).resolve().parent
REPORTS = ('development','retime-dev','geometry-dev','arrival-dev','scores','census',
           'geometry-test','arrival-test','retime-held','certificates','secondary')


def run(out,cache):
    check(sys.version_info[:3]==(3,11,15),'use CPython 3.11.15 to reproduce exact outputs')
    check(shutil.which('clang++'),'C++17 compiler clang++ required')
    check(not out.exists(),'choose a fresh output path')
    out.mkdir(parents=True)
    subprocess.run([sys.executable,'-B','-Werror','-m','unittest','-v'],cwd=HERE,check=True)
    if cache is None:
        cache = out/'input'
        fetch(cache)
    data = Trials(cache)
    check(len({sha(data.bytes(i)) for i in data.items})==186,'repeated flight digest')
    benchmark.train(cache,out)
    retiming.execute('dev',out)
    geometry.measure('geometry-dev',cache,out)
    arrival.measure('arrival-dev',cache,out)
    benchmark.test(out)
    census.summarize(cache,out)
    geometry.measure('geometry-test',cache,out)
    arrival.measure('arrival-test',cache,out)
    retiming.execute('held',out)
    certificate.study(cache,out)
    view.build(cache,out)
    for report in REPORTS:
        f = report+'.json'
        check((out/f).read_bytes()==(HERE/f).read_bytes(),'reference mismatch '+f)
    print('Matched all 11 reports, 6 policies, 186 flight records and 48 unseen layouts',flush=True)
    print('Inspect',out/'inspect.html',flush=True)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--cache',type=Path)
    args = p.parse_args()
    run(args.out.resolve(),args.cache.resolve() if args.cache else None)
