"""Fill a five-ply answer without changing a supplied attack. No network or compiled engine."""
import argparse
import json
from pathlib import Path
from certificate import validate,unique,board
from source import check,save
from bridge import finish,rules
from probe import child
from bound import minimum_cost
from train import read


def complete(fen,line):
    check(type(line) is list and len(line)==5 and all(type(s) is str for s in line),'supply five UCI moves')
    b=board(fen)
    for u in line:
        check(u in rules(b.fen())[0],'illegal recorded move')
        b.push_uci(u)
    check(b.is_checkmate(),'line must end in checkmate')
    original=child(board(fen),line[0])
    out={'':line[0]}
    for reply in rules(original.fen())[0]:
        t=child(original,reply)
        key=line[0]+reply
        moves=[line[2]] if reply==line[1] else list(rules(t.fen())[0])
        best=None
        for m in moves:
            pos=child(t,m)
            option={key:m}
            if pos.is_checkmate():
                best=option
                break
            defenses=rules(pos.fen())[0]
            if not defenses or (best and 1+len(defenses)>=len(best)):
                continue
            for r in defenses:
                available=finish(child(pos,r).fen())
                if not available:
                    if reply==line[1]:
                        raise ValueError('recorded continuation fails after '+reply+' then '+r)
                    break
                answer=line[4] if reply==line[1] and r==line[3] else available[0]
                check(answer in available)
                option[key+m+r]=answer
            else:
                best=option
        check(best,'no complete answer after '+reply)
        out.update(best)
    check(all(out[''.join(line[:i])]==line[i] for i in (0,2,4)))
    validate(fen,out)
    return out


def audit(folder):
    data=read(folder/'test.json')
    output={}
    for name,main in [('main',True),('transfer',False)]:
        result=dict(verified=0,instructions=0,added=0,longer=0,initially_complete=0,failed=[],cases=[])
        for p in data:
            if (p['length']==6)!=main:
                continue
            fen,line=p['fen'],p['line']
            minimum,cost=minimum_cost(fen,line[0])
            try:
                plan=complete(fen,line)
            except ValueError as error:
                if not str(error).startswith('recorded continuation fails after '):
                    raise
                result['failed'].append([p['index'],str(error)])
                continue
            check(len(plan)>=minimum)
            info=validate(fen,plan)
            if p['index'] in [4276,5291,6292,2025]:
                result['cases'].append(dict(info,index=p['index'],bound=minimum))
            result['verified']+=1
            result['instructions']+=len(plan)
            result['added']+=len(plan)-3
            result['longer']+=int(len(plan)>minimum)
            result['initially_complete']+=int(len(plan)==3)
        output[name]=result
    save(folder/'repair.json',output)
    print('Rechecked fixed attacks on',len(data),'puzzles',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input',type=Path,help='JSON object with fen and line')
    p.add_argument('output',type=Path)
    a=p.parse_args()
    doc=json.loads(a.input.read_text(),object_pairs_hook=unique)
    check(set(doc)=={'fen','line'})
    repaired=complete(**doc)
    record=dict(fen=doc['fen'],plan=repaired)
    with a.output.open('x') as f:
        json.dump(record,f,sort_keys=True,indent=2)
        f.write('\n')
    print(validate(**record))
