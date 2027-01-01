"""One entry point for both the generative experiment and alternate photograph transfer."""
import argparse
from pathlib import Path
import subprocess
import sys
import run
import transfer
import alignment

HERE = Path(__file__).resolve().parent


def reproduce(cache,out,offline):
    subprocess.run([sys.executable,'-B','-Werror','-m','unittest'],check=True,cwd=HERE)
    run.main(cache,out,offline)
    for phase in ('dev','test'):
        p = transfer.evaluate(cache,out,phase,not offline and phase=='dev')
        if p.read_bytes()!=(HERE/p.name).read_bytes():
            raise ValueError('alternate-view drift '+p.name)
        q = alignment.run(cache,out,phase)
        if q.read_bytes()!=(HERE/q.name).read_bytes():
            raise ValueError('registration drift '+q.name)
    for mode in ('structure','rgb'):
        data = out/'test'/(mode+'-requests.json')
        proof = out/'test'/(mode+'-proof.json')
        subprocess.run([sys.executable,'-B',str(HERE/'proof.py'),'verify',str(data),str(proof)],check=True)
    print('Verified both real-view partitions and both public certificate checks')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('cache',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--offline',action='store_true',help='Use a previously downloaded, hash-verified cache')
    args = p.parse_args()
    reproduce(args.cache,args.output,args.offline)
