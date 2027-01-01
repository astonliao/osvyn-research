"""Post-outcome controls. Keep the original 96-expansion evaluation untouched."""
from pathlib import Path
import sys
import subprocess
import random
from train import SEEDS,read,HERE
from source import sha,save,check
from certificate import validate,unique
from bridge import client
from evaluate import interval
from plans import METHODS


def request(proc,mode,position,budget=96):
    print(mode,budget,position['line'][0],position['fen'],file=proc.stdin,flush=True)
    state,n,a,c,*items=proc.stdout.readline().split()
    plan=unique([v.split(':') for v in items])
    check((int(state)==1)==bool(plan) and 1<=int(n)<=budget)
    if plan:
        validate(position['fen'],plan)
        if mode==2:
            check(position['line'][0]==plan[''])
    return dict(solved=int(bool(plan)),n=int(n),actions=int(a),checks=int(c),
                credit=(budget+1-int(n)) if plan else 0)


def run(src,folder):
    subprocess.run(['clang++','-O3','-ffp-contract=off','-std=c++17','-Wall','-Wextra','-Werror',
                    '-isystem',str(src),str(HERE/'control.cpp'),'-o',str(folder/'extra')],check=True)
    data=read(folder/'test.json')
    original=read(folder/'test-solutions.json')
    check(sha((folder/'test-solutions.json').read_bytes())==read(folder/'test-plans.json')['digest'])
    results=[[] for _ in data]
    for i,seed in enumerate(SEEDS):
        with client(folder/'extra',folder/f'policy-{seed}.txt') as player:
            for k,p in enumerate(data):
                q=[request(player.worker,m,p) for m in range(3)]
                if not original[k]['run'][i][0]['credit']:
                    q.extend(request(player.worker,3,p,b) for b in (384,1536))
                results[k].append(q)
    save(folder/'controls-raw.json',results)
    report={}
    for name,main in [('main',True),('transfer',False)]:
        ix=[k for k,v in enumerate(data) if (v['length']==6)==main]
        samples=[q for k in ix for q in results[k]]
        choices={}
        for j,arm in enumerate(['standard','learned_order','supplied','at384','at1536']):
            rows=[q[j] for q in samples if len(q)>j]
            choices[arm]=dict(n=len(rows),solved=sum(x['solved'] for x in rows),
                 cost=sum(x['n'] for x in rows),actions=sum(x['actions'] for x in rows),
                 checks=sum(x['checks'] for x in rows))
            if j<3:
                choices[arm]['area']=sum(x['credit'] for x in rows)/(96*len(rows))
                choices[arm]['curve']=[sum(x['credit']>=97-b for x in rows) for b in range(1,97)]
        cases=[]
        groups={}
        for k in ix:
            sums=groups.setdefault(data[k]['group'],[0]*7)
            for old,new in zip(original[k]['run'],results[k]):
                for j,alt in enumerate(old[1:]+new[:2]):
                    sums[j]+=old[0]['credit']-alt['credit']
                sums[-1]+=96
            if any(x[0]['credit']==0 for x in original[k]['run']):
                cases.append(dict(row=data[k]['index'],prescribed=data[k]['line'][0],
                                  fixed=[q[2]['solved'] for q in results[k]],
                                  extended=[[v['solved'] for v in q[3:]] for q in results[k]]))
        pool=[groups[k] for k in sorted(groups)]
        rng=random.Random(8803)
        draws=[]
        for _ in range(5000):
            *changes,count=map(sum,zip(*(rng.choice(pool) for _ in pool)))
            draws.append([min(changes)/count])
        *diff,count=map(sum,zip(*pool))
        report[name]=dict(arms=choices,change=min(diff)/count,interval=interval(draws,0),
                          rivals=list(METHODS[1:])+['standard','learned_order'],differences=[d/count for d in diff],
                          cases=cases)
    report['digest']=sha((folder/'controls-raw.json').read_bytes())
    save(folder/'controls.json',report)
    print('Verified conventional controls and extended budgets',flush=True)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))

