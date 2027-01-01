"""Create and check an explicit mate strategy, indexed by UCI move histories."""
import argparse
import json
from pathlib import Path
import subprocess
import chess
from source import check,save,acquire
from bridge import rules,finish

HERE=Path(__file__).resolve().parent


def board(fen):
    b=chess.Board(fen)
    check(b.is_valid() and b.fullmove_number<=32000 and b.halfmove_clock<240,'invalid or unsupported board')
    return b


def validate(fen,plan):
    """Verification needs no search engine, model, recorded variation or source network."""
    check(type(plan) is dict and all(type(k) is str and type(v) is str for k,v in plan.items()))
    b=board(fen)
    used=set()
    def visit(path,left):
        legal,_=rules(b.fen())
        if not legal:
            check(left%2==0 and b.is_checkmate(),'line survived or attacker stopped')
            return 1
        check(left>0,'unresolved defense '+path)
        if left%2:
            check(path in plan,'missing attack after '+path)
            move=plan[path]
            check(move in legal,'illegal instruction')
            used.add(path)
            legal=(move,)
        count=0
        for u in legal:
            b.push_uci(u)
            count+=visit(path+u,left-1)
            b.pop()
        return count
    leaves=visit('',5)
    check(used==set(plan),'unused instructions')
    return dict(instructions=len(used),mates=leaves)


def unique(items):
    d=dict(items)
    check(len(d)==len(items),'repeated key')
    return d


def load(path):
    document=json.loads(path.read_text(),object_pairs_hook=unique)
    check(type(document) is dict and set(document)=={'fen','plan'})
    return document


def compile_plan(root,exe):
    subprocess.run(['clang++','-O3','-std=c++17','-ffp-contract=off','-Wall','-Wextra','-Werror',
                    '-isystem',str(root),str(HERE/'plan.cpp'),'-o',str(exe)],check=True)


def request(proc,method,fen,limit=96):
    normal=board(fen).fen()
    print(method,limit,normal,file=proc.stdin,flush=True)
    status,n,actions,checks,chosen,*pairs=proc.stdout.readline().split()
    plan=unique([x.split(':') for x in pairs])
    ok=int(status)
    check(ok in (-1,0,1) and 1<=int(n)<=limit and bool(plan)==(ok==1))
    return dict(status=ok,visits=int(n),actions=int(actions),check_scans=int(checks),first=chosen,plan=plan)


def main(args):
    if args.check:
        print(validate(**load(args.check)))
        return
    check(args.output and not args.output.exists(),'choose a new output file')
    b=board(args.fen)
    check(2<=args.budget<=4096)
    import tempfile
    from bridge import client
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        acquire(root)
        exe=root/'produce'
        compile_plan(root,exe)
        with client(exe) as player:
            r=request(player.worker,3,b.fen(),args.budget)
        check(r['status']==1,'no proof within limit')
        record=dict(fen=b.fen(),plan=r['plan'])
        print(validate(**record))
        with args.output.open('x') as out:
            json.dump(record,out,indent=2,sort_keys=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',type=Path,help='offline JSON verification')
    mode.add_argument('--fen',help='legal standard chess position. Generate using fixed depth-first order')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--budget',type=int,default=96)
    main(parser.parse_args())

