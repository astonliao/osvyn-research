"""Build the original simulator, fit the two families and check equal budgets before evaluation."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from archive import check
from census import store
import courses
import trace

HERE = Path(__file__).resolve().parent
SEEDS = (251,677,823)


def build(folder):
    for program in ('simulate','validate'):
        subprocess.run(['clang++','-std=c++17','-O2','-ffp-contract=off','-Wall','-Wextra','-Werror',
                        '-pedantic-errors',str(HERE/(program+'.cpp')),'-o',str(folder/program)],check=True)
    subprocess.run([str((folder/'validate').resolve())],check=True)


def digest(folder):
    selected = [*folder.glob('*.q'),*folder.glob('*.training'),*folder.glob('*.dev'),folder/'courses.txt']
    check(len(selected)==13)
    return {p.name:sha256(p.read_bytes()).hexdigest() for p in selected}


def summary(rows):
    return dict(n=len(rows),mean=sum(r[7] for r in rows)/len(rows),
                complete=sum(r[4]==1 for r in rows),active=int(sum(r[6] for r in rows)))


def parse(path):
    return [list(map(float,row.split())) for row in path.read_text().splitlines()]


def development(folder,spec):
    result = dict(training={},courses=spec,replications=[],artifacts=digest(folder))
    for seed in SEEDS:
        fitting = parse(folder/f'{seed}.training')
        checking = parse(folder/f'{seed}.dev')
        a,b = {},{}
        for table,target,n in ((fitting,a,120),(checking,b,36)):
            for arm in (0,1):
                sub = [r for r in table if r[1]==arm and r[0]>=0]
                by = [[r for r in sub if r[0]==i] for i in range(12)]
                check(all(len(z)==n and len(set(r[3] for r in z))==n for z in by))
                check(all(sorted(r[3] for r in by[0])==sorted(r[3] for r in z) for z in by))
                expected = set(range(100,124)) if n==120 else set(range(200,212))
                check(all({int(r[2]) for r in z}==expected for z in by))
                target[str(arm)] = [summary(rows) for rows in by]
            check([r[:1]+r[2:4] for r in table if r[1]==0]==[r[:1]+r[2:4] for r in table if r[1]==1])
        check(all(0<=r[8]<=24 and abs(24-r[7]-r[8])<1e-10 for r in fitting))
        selected = {arm:min(range(12),key=lambda k:values[k]['mean']) for arm,values in b.items()}
        policies = [parse(folder/f'{seed}-{arm}.q') for arm in (0,1)]
        check(int(policies[0][0][0])==selected['0'] and policies[1][0]==[-1])
        check(all(len(row)==6 for row in policies[1][1:]))
        trained = sum(max(row)>0 for row in policies[1][1:])
        source = {str(arm):summary([r for r in checking if r[0]==-1 and r[1]==arm]) for arm in [0,1]}
        result['training'][str(seed)] = dict(fit=a,dev=b,selected=selected,source=source,learned_rows=trained)
    for arm in (0,1):
        for layout in (0,201):
            result['replications'].append(trace.replay(folder/'simulate',folder,251,arm,layout,0,4))
    store(folder/'development.json',result)
    return result


def train(cache,folder):
    info = courses.make(cache,folder)
    build(folder)
    subprocess.run([str((folder/'simulate').resolve()),'fit',str(folder)],check=True)
    development(folder,info)
    print('Checked all training and development budgets and four scalar replays',flush=True)


def test(folder):
    import score
    fit = json.loads((folder/'development.json').read_text())
    check(fit['artifacts']==digest(folder),'pretest drift')
    subprocess.run([str((folder/'simulate').resolve()),'test',str(folder)],check=True)
    check(fit['artifacts']==digest(folder),'evaluation drift')
    score.evaluate(folder)


if __name__=='__main__':
    if sys.argv[1]=='train':
        train(Path(sys.argv[2]),Path(sys.argv[3]))
    elif sys.argv[1]=='test':
        test(Path(sys.argv[2]))
    else:
        raise SystemExit(2)
