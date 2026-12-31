"""Reproduce the Osvyn review-queue test in a disposable local folder."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import audit
import benchmark
import example

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,default=Path('replay'))
    a = p.parse_args()
    if os.name!='posix' or not hasattr(os,'fork') or sys.version_info[:2]!=(3,11):
        raise SystemExit('Use a dedicated CPython 3.11 process on a POSIX system with fork.')
    dest = a.directory.resolve()
    dest.mkdir(parents=True,exist_ok=True)
    if any(x.name!='cache' for x in dest.iterdir()):
        raise SystemExit('Choose a new folder, optionally with a previously verified cache.')
    cache = dest/'cache'
    for args in [['test.py',str(cache)],['regression.py']]:
        subprocess.run([sys.executable,'-B',str(HERE/args[0]),*args[1:]],check=True)
    example.demo(dest/'example',cache)
    current = benchmark.run(dest)
    audit.verify(dest)
    reference = json.loads((HERE/'reference.json').read_text())
    if current != reference:
        raise SystemExit('Result mismatch. Inspect the episode and timing reports.')
    for mode, r in current['results'].items():
        x = r['changed']
        print(mode,x['complete'],'correct',x['incorrect'],'incorrect effects',
              x['false_block'],'false blocks',x['calls'],'calls')
    print('Matched complete reference. Wall and CPU timing are reported separately in',dest)


if __name__ == '__main__':
    main()
