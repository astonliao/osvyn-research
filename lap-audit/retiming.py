"""Post-development intervention. Report losses as well as recoveries."""
import json
from pathlib import Path
import subprocess
import sys
from archive import check,sha
from benchmark import digest,HERE
from census import store
from score import Race,metrics,paired
import courses


def report(block):
    m = metrics(block)
    m['original'] = m.pop('tracker')
    m['retimed'] = m.pop('learner')
    return m


def execute(mode,path):
    d = json.loads((path/'development.json').read_text())
    check(digest(path)==d['artifacts'])
    if mode=='dev':
        subprocess.run(['clang++','-std=c++17','-ffp-contract=off','-O2','-Wall','-Wextra','-Werror',
                        '-pedantic-errors',str(HERE/'retime.cpp'),'-o',str(path/'retime')],check=True)
    subprocess.run([str((path/'retime').resolve()),mode,str(path)],check=True)
    raw = path/('retime-'+mode+'.txt')
    r = [Race(x) for x in raw.read_text().splitlines()]
    def key(x):
        return x.env,x.arm,x.steps
    block = list(zip(r[::2],r[1::2],strict=True))
    check(all(key(x)==key(y) for x,y in block))
    check(len({key(x) for x,y in block})==len(block))
    result = dict(digest=sha(raw.read_bytes()))
    if mode=='dev':
        check(len(block)==38)
        for n in (4,8):
            out = {}
            for arm in (0,1):
                group = [(a,b) for a,b in block if a.arm==arm and a.layout==0 and a.steps==n]
                check(len(group)==9)
                out[str(arm)] = report(group)
            cases = [[a.env,a.arm,a.code,b.code,a.gates,b.gates,a.score,b.score]
                     for a,b in block if a.seed==251 and a.env%10==0 and a.steps==n]
            check(len(cases)==3)
            out['examples'] = cases
            out['pass'] = all(a!=1 and b==1 for _,_,a,b,*_ in cases) and all(
                out[str(i)]['retimed']['success']>=6 for i in (0,1))
            result[str(n)] = out
    else:
        original = [Race(row) for row in (path/'held.txt').read_text().splitlines()]
        check(len(block)==len(original)==1728 and
              {key(a):a.line for a,b in block}=={key(a):a.line for a in original})
        maps = {k:v for k,v in courses.read(path/'courses.txt').items() if k>=300}
        for n in (4,8):
            out = {}
            for arm in (0,1):
                group = [(a,b) for a,b in block if a.arm==arm and a.steps==n]
                check(len(group)==432)
                m = report(group)
                m['intervals'] = paired(group,maps)
                m['family'] = {k:report([(a,b) for a,b in group if maps[a.layout][0]==k])
                               for k in ('long','high','eight')}
                m['pass'] = m['completion_points']>=5 and m['intervals'][1][0]>0 and m['change_percent']<=0
                out[str(arm)] = m
            out['pass'] = all(m['pass'] for m in out.values())
            result[str(n)] = out
    result['pass'] = all(result[n]['pass'] for n in ('4','8'))
    store(path/('retime-'+mode+'.json'),result)
    print('Retiming',mode,'verified',len(block),'pairs, passed targets',result['pass'],flush=True)


if __name__=='__main__':
    execute(sys.argv[1],Path(sys.argv[2]))
