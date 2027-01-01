"""Run the fixed five methods on independent openings. Publish aggregates and reproducible variations."""
import math
import json
import random
from collections import Counter
from pathlib import Path
import sys
import chess
from train import read,SEEDS
from source import check,sha,save
from bridge import client
from probe import judge,oracle,replay_case,METHODS,COST


def table(data,folder,name):
    models=read(folder/'models.json')
    check([x['seed'] for x in models]==list(SEEDS))
    with client(folder/'player') as player:
        truth=[oracle(r,player) for r in data]
    print('Checked all prescribed first attacks',len(truth),flush=True)
    answers=[]
    for model in models:
        path=folder/f"policy-{model['seed']}.txt"
        check(sha(path.read_bytes())==model['model'])
        with client(folder/'player',path) as player:
            seed=[]
            for puzzle,reference in zip(data,truth):
                row=[]
                for mode in range(5):
                    x=judge(puzzle,player,mode,reference)
                    replay_case(puzzle,player,mode,x)
                    row.append(x)
                seed.append(row)
        answers.append(seed)
        print('Replayed defense witnesses for',model['seed'],flush=True)
    check(all(answers[0][i][2:]==a[i][2:] for a in answers[1:] for i in range(len(data))))
    for i in range(len(data)):
        raw=json.dumps(dict(answer=[seed[i] for seed in answers],oracle=truth[i]),sort_keys=True)
        trace=folder/(name+'-traces')
        trace.mkdir(exist_ok=True)
        (trace/str(data[i]['index'])).write_text(raw)
    return truth,answers


def interval(rows,field):
    ordered=sorted(z[field] for z in rows)
    def quantile(q):
        r=(len(ordered)-1)*q
        return ordered[int(r)]*(1-(r%1))+ordered[math.ceil(r)]*(r%1)
    return [quantile(.025),quantile(.975)]


def boot(keys,triples):
    blocks={}
    for key,counts in zip(keys,triples):
        if key not in blocks:
            blocks[key]=[0]*(len(counts)+1)
        block=blocks[key]
        for i,x in enumerate(counts):
            block[i]+=x
        block[-1]+=3
    rng=random.Random(8803)
    clusters=[blocks[k] for k in sorted(blocks)]
    draws=[]
    for _ in range(5000):
        sample=[rng.choice(clusters) for j in clusters]
        *sums,n=map(sum,zip(*sample))
        draws.append([s/n for s in sums])
    return [interval(draws,i) for i in range(len(triples[0]))]


def summarize(data,truth,answers,ix):
    check(ix)
    n=len(ix)
    def positions(ms,j):
        return [answers[ms][i][j] for i in ix]
    methods={}
    for j,label in enumerate(METHODS):
        per=[]
        for ms in range(3):
            rows=positions(ms,j)
            counts={k:sum(x[k] for x in rows) for k in
                    ['line','robust','hidden','opposite','execution','refuted','defenses','second']}
            check(counts['line']-counts['hidden']==counts['robust']-counts['opposite'])
            check(counts['execution']+counts['refuted']==counts['hidden'])
            for k in ('cost','root'):
                counts[k]={z:sum(x[k][z] for x in rows) for z in (*COST,'decisions')}
            counts['proven_first']=sum(x['proof']==1 for x in rows)
            counts['lost_after_proof']=sum(x['proof']==1 and not x['robust'] for x in rows)
            counts['sampled']=[]
            for l in range(3):
                v=[x['cheaper'][l] for x in rows if x['line']]
                counts['sampled'].append({k:sum(x[k] for x in v) for k in ['queried','found','visits']})
            per.append(counts)
        methods[label]=dict(seeds=per)
        for k in ['line','robust','hidden','opposite','execution','refuted']:
            methods[label][k]=sum(x[k] for x in per)
    groups=[data[i]['group'] for i in ix]
    block=[]; examples=[]; seen=set()
    labels=['protected-puct','protected-proof','protected-control','protected-fixed','hidden','reverse']
    by={}
    for i in ix:
        b=chess.Board(data[i]['fen'])
        side='white' if b.turn else 'black'
        forcing='checking' if b.gives_check(chess.Move.from_uci(data[i]['line'][0])) else 'quiet'
        passed=[sum(a[i][j]['robust'] for a in answers) for j in range(5)]
        changes=[passed[1]-passed[k] for k in (0,2,4,3)]
        base=[a[i][0] for a in answers]
        block.append(changes+[sum(r[key] for r in base) for key in ('hidden','opposite')])
        for sub in [side,forcing]:
            row=by.setdefault(sub,dict(n=0,d=0))
            row['d']+=changes[0]
            row['n']+=1
        for seed,r in zip(SEEDS,base):
            if r['hidden']:
                seen.add(data[i]['group'])
                if len(examples)<3 and not any(e['row']==data[i]['index'] for e in examples):
                    examples.append(dict(row=data[i]['index'],seed=seed,line=data[i]['line'],failure=r['case'],
                                         can_force=not r['refuted'],reply_fix=truth[i][r['case'][1]]))
    comparisons={}
    for j,ci in enumerate(boot(groups,block)):
        comparisons[labels[j]]=dict(change=sum(z[j] for z in block)/(3*n),interval=ci)
    for v in by.values():
        v['delta']=v['d']/(3*v['n'])
    p=methods['puct']; a=methods['protected']
    robust_delta=comparisons[labels[0]]
    single=[x['robust']-y['robust'] for x,y in zip(a['seeds'],p['seeds'])]
    criteria=dict(size=robust_delta['change']>=.05,positive=robust_delta['interval'][0]>0,
                  repeat=sum(x>0 for x in single)>=2,
                  strong=all(comparisons[k]['change']>=-.02 for k in labels[1:4]),
                  regression=all(z['n']<15 or z['delta']>=-.10 for z in by.values()))
    test=dict(material=p['line']>0 and p['hidden']/p['line']>=.05,groups=len(seen)>=3,
              positive=comparisons['hidden']['interval'][0]>0)
    att=dict(forced=sum(all(truth[i].values()) for i in ix),replies=sum(len(truth[i]) for i in ix),
             multiple=sum(len(truth[i])>1 for i in ix))
    return dict(n=n,groups=len(set(groups)),methods=methods,comparisons=comparisons,subgroups=by,
                seed_changes=single,criteria=criteria,policy=all(criteria.values()),audit=all(test.values()),
                audit_gates=test,affected=len(seen),examples=examples,prescribed=att)


def run(folder,part):
    check(part in ('dev','test'))
    path=folder/(part+'.json')
    check(sha(path.read_bytes())==read(folder/'inventory.json')['split'][part]['digest'])
    data=read(path)
    check(all(r['part']==part and r['horizon']==5 for r in data))
    truth,answers=table(data,folder,part)
    parts={name:summarize(data,truth,answers,[i for i,x in enumerate(data) if (x['length']==6)==primary])
           for name,primary in [('main',True),('transfer',False)]}
    parts['trace']=sha(''.join(sha((folder/(part+'-traces')/str(x['index'])).read_bytes()) for x in data).encode())
    save(folder/(part+'-results.json'),parts)
    print('Completed opening resampling and recorded all three seeds',part,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])

