"""Compare legal action sets with a second move generator and record search cost."""
from pathlib import Path
import subprocess
from contextlib import contextmanager
from functools import lru_cache
import chess
from source import check
from train import mates


@lru_cache(maxsize=65536)
def rules(fen):
    b=chess.Board(fen)
    return tuple(sorted(x.uci() for x in b.legal_moves)),b.is_check()


@lru_cache(maxsize=16384)
def finish(fen):
    return tuple(mates(chess.Board(fen)))


class Player:
    def __init__(self,worker):
        self.worker=worker
        self.checked=set()

    def command(self,mode,h,budget,fen):
        print(mode,h,budget,fen,file=self.worker.stdin,flush=True)
        line=self.worker.stdout.readline()
        check(line,'engine ended')
        return line.split()

    def legal(self,b):
        fen=b.fen()
        expected,check_flag=rules(fen)
        if fen not in self.checked:
            state,*moves=self.command(5,1,2,fen)
            check(state==('check' if check_flag else 'clear') and tuple(sorted(moves))==expected,
                  'legal position disagreement')
            self.checked.add(fen)
        return expected

    def choose(self,b,mode,h,budget=96):
        fen=b.fen()
        action,n,k,win,actions,checks,*moves=self.command(mode,h,budget,fen)
        n,k,win,actions,checks=map(int,(n,k,win,actions,checks))
        legal,flag=rules(fen)
        check(tuple(sorted(moves))==legal and 0<k<=n<=budget)
        check(win in (-1,0,1) and (win or n==budget))
        check(mode not in (1,2,4) or k==n,'revisited solved node')
        if n==1:
            immediate=finish(fen)
            check((action in immediate) if immediate else (action=='-' and (not legal or h==1)))
            check(win==(1 if (immediate and h%2) or (not legal and flag and h%2==0) else -1))
        else:
            check(action in legal and h>1)
        return action,dict(visits=n,expanded=k,actions=actions,check_scans=checks,proof=win)


@contextmanager
def client(exe,model='-'):
    with subprocess.Popen([str(Path(exe).resolve()),'serve',str(model)],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,text=True) as worker:
        try:
            yield Player(worker)
        finally:
            worker.stdin.close()
            check(worker.wait()==0)

