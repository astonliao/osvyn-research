"""Self-play on legal positions. The only targets are visits and the terminal reward."""
import json
import subprocess
import sys
from pathlib import Path
import math
import chess
from source import sha,check,key,save,acquire

HERE=Path(__file__).resolve().parent
SEEDS=(13,59,131)


def build(root,exe):
    acquire(root)
    subprocess.run(['clang++','-O3','-std=c++17','-ffp-contract=off','-Wall','-Wextra','-Werror',
        '-isystem',str(root),str(HERE/'engine.cpp'),'-o',str(exe)],check=True)


def read(path):
    return json.loads(path.read_text())


def new_game(b,h,moves):
    check(0<=len(moves)<=h)
    keys=[key(b)]
    for m in moves:
        b.push_uci(m)
        keys.append(key(b))
    victory=b.is_checkmate() and len(moves)%2==1
    if not (b.is_checkmate() or b.is_stalemate()):
        check(len(moves)==h-1,'unfinished episode')
        check(not mates(b),'overlooked immediate mate')
    return 1 if victory else -1,keys


def mates(b):
    out=[]
    for move in b.legal_moves:
        if b.gives_check(move):
            b.push(move)
            if b.is_checkmate():
                out.append(move.uci())
            b.pop()
    return sorted(out)


def fit(folder,seed,starts,reserved):
    model=folder/f'policy-{seed}.txt'
    details=[]
    trace=[]
    with subprocess.Popen([str(folder/'player'),'fit',str(seed),str(model)],
                          text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as engine:
        print(len(starts),file=engine.stdin)
        for r in starts:
            print(r['horizon'],r['fen'],file=engine.stdin)
        engine.stdin.flush()
        for iteration in range(4):
            stats=dict(episodes=0,excluded=0,examples=0,visits=0,wins=0,accepted_wins=0)
            for _ in range(512):
                line=engine.stdout.readline().strip()
                trace.append(line)
                prefix,report=line.split(' | ')
                label,index,*moves=prefix.split()
                outcome,count,spent=map(int,report.split())
                entry=starts[int(index)]
                check(label=='episode' and 0<=int(index)<len(starts))
                expected,keys=new_game(chess.Board(entry['fen']),entry['horizon'],moves)
                check(outcome==expected and 0<=count<=len(moves) and spent==32*count+1)
                accept=reserved.isdisjoint(keys)
                print(int(accept),file=engine.stdin,flush=True)
                stats['episodes']+=1
                stats['excluded']+=int(not accept)
                stats['examples']+=count*accept
                stats['wins']+=int(outcome==1)
                stats['accepted_wins']+=int(outcome==1 and accept)
                stats['visits']+=spent
            check(engine.stdout.readline().strip()=='batch '+str(stats['examples']))
            details.append(stats)
            print('Self-play',seed,iteration+1,stats,flush=True)
        engine.stdin.close()
        check(engine.wait()==0)
    params=list(map(float,model.read_text().split()))
    check(len(params)==44 and all(map(math.isfinite,params)) and any(params[:22]) and any(params[22:]))
    return dict(seed=seed,model=sha(model.read_bytes()),trace=sha('\n'.join(trace).encode()),rounds=details)


def train(root,folder):
    check((folder/'inventory.json').read_bytes()==(HERE/'inventory.json').read_bytes())
    check(sha((folder/'fit.json').read_bytes())==read(folder/'inventory.json')['split']['fit']['digest'])
    starts=read(folder/'fit.json')
    check(all(row['part']=='fit' for row in starts))
    reserved=set(read(folder/'blocked.json'))
    check(len(reserved)==read(folder/'inventory.json')['blocked'])
    build(root,folder/'player')
    results=[fit(folder,seed,starts,reserved) for seed in SEEDS]
    check(len({s['model'] for s in results})==3)
    save(folder/'models.json',results)


if __name__=='__main__':
    train(*map(Path,sys.argv[1:]))

