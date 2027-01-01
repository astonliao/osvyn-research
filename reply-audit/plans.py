"""Evaluate the prespecified anytime comparison and verify each instruction independently."""
from functools import lru_cache
from pathlib import Path
import json
import random
import sys
from bridge import client,rules,finish
from certificate import compile_plan,validate,request,board
from probe import child
from train import read,SEEDS
from source import check,sha,save
from evaluate import interval

METHODS=('learned','heuristic','numbers','depth','learned_depth')


@lru_cache(maxsize=8192)
def minimum(fen):
    b=board(fen)
    if finish(fen):
        return 1
    best=None
    for m in list(b.legal_moves):
        b.push(m)
        replies=rules(b.fen())[0]
        if replies and (best is None or 1+len(replies)<best):
            if all(finish(child(b,u).fen()) for u in replies):
                best=1+len(replies)
        b.pop()
    check(best is not None)
    return best


@lru_cache(maxsize=4096)
def shortest(fen,first):
    b=child(board(fen),first)
    if b.is_checkmate():
        return 1
    answers=rules(b.fen())[0]
    check(answers)
    return 1+sum(minimum(child(b,r).fen()) for r in answers)


def passes(fen,plan):
    try:
        validate(fen,plan)
        return True
    except ValueError:
        return False


def compare(folder,part,data):
    traces=folder/(part+'-traces')
    base=[read(traces/str(r['index']))['answer'] for r in data]
    rows=[]
    for r in data:
        line=r['line']
        one={''.join(line[:i]):line[i] for i in (0,2,4)}
        rows.append(dict(line_complete=int(passes(r['fen'],one)),run=[]))
    for ms,seed in enumerate(SEEDS):
        path=folder/f'policy-{seed}.txt'
        check(sha(path.read_bytes())==read(folder/'models.json')[ms]['model'])
        with client(folder/'plan',path) as player:
            for i,p in enumerate(data):
                fen=p['fen']
                values=[]
                for method in range(5):
                    x=request(player.worker,method,fen)
                    if method<3:
                        ref=base[i][ms][(1,4,2)[method]]
                        check(x['status']==ref['proof'] and x['first']==ref['first'])
                        check(all(x[k]==ref['root'][k] for k in ('visits','actions','check_scans')))
                    proof=x.pop('plan')
                    if proof:
                        x.update(validate(fen,proof))
                        lower=shortest(fen,proof[''])
                        check(lower<=len(proof))
                        omitted=sorted(proof)[-1]
                        check(not passes(fen,{k:v for k,v in proof.items() if k!=omitted}))
                        x.update(minimum=lower,plan=sha(json.dumps(proof,sort_keys=True).encode()))
                        if method==0 and ms==0:
                            x['tree']=proof
                    x['credit']=97-x['visits'] if x['status']==1 else 0
                    values.append(x)
                rows[i]['run'].append(values)
        print('Recomputed all search trees, checked every plan and deletion',part,seed,flush=True)
    return rows


def summary(data,rows):
    n=len(rows)
    output={}
    for j,name in enumerate(METHODS):
        runs=[r['run'][i][j] for r in rows for i in range(3)]
        solved=[r for r in runs if r['credit']]
        item={k:sum(x[k] for x in runs) for k in ('visits','actions','check_scans','credit')}
        item.update(verified=len(solved),area=item['credit']/(3*n*96),
                    minimum=sum(x['minimum'] for x in solved),
                    supplied=sum(x['instructions'] for x in solved),
                    optimal=sum(x['minimum']==x['instructions'] for x in solved),
                    by_budget=[sum(x['visits']<=b for x in solved) for b in range(1,97)],
                    seed_area=[sum(x['run'][i][j]['credit'] for x in rows)/(n*96) for i in range(3)])
        check(sum(item['by_budget'])==item['credit'])
        output[name]=item
    current=output['learned']
    strongest=max(METHODS[1:],key=lambda k:output[k]['area'])
    average=current['area']-output[strongest]['area']
    effects=[x-y for x,y in zip(current['seed_area'],output[strongest]['seed_area'])]
    clusters={}
    for record,r in zip(data,rows):
        block=clusters.setdefault(record['group'],[0]*5)
        for j in range(4):
            block[j]+=sum(a[0]['credit']-a[j+1]['credit'] for a in r['run'])
        block[4]+=288
    pool=[clusters[k] for k in sorted(clusters)]
    rng=random.Random(8803)
    draws=[]
    for _ in range(5000):
        *t,u=map(sum,zip(*(rng.choice(pool) for _ in pool)))
        draws.append([a/u for a in [*t,min(t)]])
    c=interval(draws,4)
    gates=dict(gain=average>=.05,positive=c[0]>0,seed=sum(x>0 for x in effects)>=2,
               ceiling=all(current['verified']>=q['verified']-.02*3*n for q in output.values()))
    return dict(n=n,groups=len(pool),line_complete=sum(x['line_complete'] for x in rows),methods=output,
        strongest=strongest,change=average,joint=c,individual={k:interval(draws,j) for j,k in enumerate(METHODS[1:])},
        seed_change=effects,criteria=gates,passed=all(gates.values()))


def run(root,folder,part):
    compile_plan(root,folder/'plan')
    data=read(folder/(part+'.json'))
    check(sha((folder/(part+'.json')).read_bytes())==read(folder/'inventory.json')['split'][part]['digest'])
    outputs=compare(folder,part,data)
    save(folder/(part+'-solutions.json'),outputs)
    report={}
    for name,main in [('main',True),('transfer',False)]:
        ix=[i for i,d in enumerate(data) if (d['length']==6)==main]
        report[name]=summary([data[i] for i in ix],[outputs[i] for i in ix])
    report['digest']=sha((folder/(part+'-solutions.json')).read_bytes())
    save(folder/(part+'-plans.json'),report)
    print('Verified every move and prefix count',part,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])

