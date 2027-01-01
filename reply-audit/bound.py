"""Lower bound for emitting one strategy with the specified node expansion routine."""
import sys
from pathlib import Path
from plans import shortest,minimum
from certificate import board
from probe import child
from bridge import rules
from train import read
from source import save,check


def minimum_cost(fen,first):
    b=child(board(fen),first)
    if b.is_checkmate():
        return 1,1
    lengths=[minimum(child(b,r).fen()) for r in rules(b.fen())[0]]
    check(lengths and min(lengths)>=1)
    instructions=1+sum(lengths)
    check(instructions==shortest(fen,first))
    return instructions,2+sum(n+(n>1) for n in lengths)


def run(folder):
    data=read(folder/'test.json')
    solutions=read(folder/'test-solutions.json')
    failures=read(folder/'controls.json')
    extra=read(folder/'controls-raw.json')
    out={}
    for name,main in [('main',True),('transfer',False)]:
        examples={x['row'] for x in failures[name]['cases']}
        exp=[]
        for i,r in enumerate(data):
            if (r['length']==6)!=main:
                continue
            instructions,cost=minimum_cost(r['fen'],r['line'][0])
            for t in extra[i]:
                if t[2]['solved']:
                    check(t[2]['n']>=cost)
            for seed in solutions[i]['run']:
                for arm in seed:
                    if arm['credit'] and arm['first']==r['line'][0]:
                        check(arm['visits']>=cost)
            exp.append(dict(row=r['index'],instructions=instructions,cost=cost))
        out[name]=dict(n=len(exp),instructions=sum(z['instructions'] for z in exp),
            minimum_total=sum(z['cost'] for z in exp),maximum=max(z['cost'] for z in exp),
            cases=[z for z in exp if z['row'] in examples],over96=sum(z['cost']>96 for z in exp))
    save(folder/'bound.json',out)


if __name__=='__main__':
    run(Path(sys.argv[1]))

