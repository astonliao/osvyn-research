"""One command to verify source data, learn from self-play and rebuild all reports."""
from pathlib import Path
from argparse import ArgumentParser
import os
import sys
import subprocess
import controls,bound,repair,viewer
from source import prepare,check
from train import build,train,HERE
from evaluate import run as evaluate
from certificate import compile_plan
from plans import run as prove


def run(root):
    check(sys.version_info[:3]==(3,11,15),'use the pinned Python release')
    check(not root.exists(),'choose a new output folder')
    os.umask(0o077)
    src,work=root/'input',root/'experiment'
    def confirm(name):
        check((HERE/name).read_bytes()==(work/name).read_bytes(),'unexpected '+name)
        print('Matched',name,flush=True)
    prepare(src,work)
    confirm('inventory.json')
    build(src,work/'player')
    compile_plan(src,work/'plan')
    env=dict(os.environ,PLAYER=str(work/'player'),PLAN=str(work/'plan'))
    subprocess.run([sys.executable,'-B','-Werror','-m','unittest','-v'],cwd=HERE,env=env,check=True)
    train(src,work)
    confirm('models.json')
    for part in ('dev','test'):
        evaluate(work,part)
        confirm(part+'-results.json')
        prove(src,work,part)
        confirm(part+'-plans.json')
    controls.run(src,work)
    confirm('controls.json')
    bound.run(work)
    confirm('bound.json')
    repair.audit(work)
    confirm('repair.json')
    (work/'inspect.html').write_text(viewer.build(HERE))
    confirm('inspect.html')
    print('All nine reports and offline viewer reproduced.',flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('output',type=Path)
    run(p.parse_args().output.resolve())

