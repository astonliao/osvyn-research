"""Explicit quantified play. Never substitute a recorded opponent reply for all replies."""
from collections import Counter
from functools import lru_cache
import chess
from source import check
from bridge import rules,finish

METHODS=('puct','protected','proof','fixed','control')
COST=('visits','expanded','actions','check_scans')


def child(b,m):
    x=b.copy(stack=False)
    x.push_uci(m)
    return x


@lru_cache(maxsize=8192)
def two(fen):
    """Independent existence of mate in at most two moves for the side to move."""
    b=chess.Board(fen)
    direct=finish(fen)
    if direct:
        return direct[0]
    for m in sorted(b.legal_moves,key=lambda m:(not b.gives_check(m),m.uci())):
        b.push(m)
        replies=sorted(b.legal_moves,key=lambda r:(not b.gives_check(r),r.uci()))
        success=bool(replies)
        for r in replies:
            b.push(r)
            available=finish(b.fen())
            b.pop()
            if not available:
                success=False
                break
        b.pop()
        if success:
            return m.uci()
    return None


def oracle(puzzle,client):
    after=child(chess.Board(puzzle['fen']),puzzle['line'][0])
    replies=client.legal(after)
    check(replies,'recorded line has no defense')
    answers={}
    for move in replies:
        board=child(after,move)
        client.legal(board)
        z=two(board.fen())
        if z is not None:
            target=child(board,z)
            legal=client.legal(target)
            check(target.is_checkmate() or legal)
            for response in legal:
                t=child(target,response)
                mate,_=client.choose(t,2,1)
                check(mate!='-' and child(t,mate).is_checkmate())
        answers[move]=z
    return answers


def add_cost(cost,usage):
    for k in COST:
        cost[k]+=usage[k]
    cost['decisions']+=1


def analyze_reply(b,client,mode):
    actions=client.legal(b)
    z,stat=client.choose(b,mode,3)
    cost=Counter()
    add_cost(cost,stat)
    outcome=dict(action=z,n=len(actions),checks=sum(b.gives_check(m) for m in b.legal_moves),
                 cost=cost,bad=[],final=0)
    if z=='-':
        check(not actions)
        return dict(outcome,passed=False)
    t=child(b,z)
    defenses=client.legal(t)
    outcome['final']=len(defenses)
    for r in defenses:
        pos=child(t,r)
        last,stats=client.choose(pos,mode,1)
        add_cost(cost,stats)
        if last=='-':
            outcome['bad'].append(r)
        else:
            check(child(pos,last).is_checkmate())
    success=bool(defenses or t.is_checkmate()) and not outcome['bad']
    check(stat['proof']==0 or stat['proof']==(1 if success else -1))
    return dict(outcome,passed=success)


def line_check(b,line,first,branches):
    after=child(b,first)
    if first!=line[0]:
        return after.is_checkmate()
    after.push_uci(line[1])
    z=branches[line[1]]['action']
    check(z!='-')
    after.push_uci(z)
    if z!=line[2]:
        return after.is_checkmate()
    after.push_uci(line[3])
    check(line[4] in finish(after.fen()))
    return True


def select(branches,recorded):
    eligible=sorted(set(branches)-{recorded})
    if not eligible:
        return [None]*3
    return [eligible[0]]+[min(eligible,key=lambda u:branches[u][k]) for k in ('n','checks')]


def judge(puzzle,client,mode,truth,budget=96):
    b=chess.Board(puzzle['fen'])
    line=puzzle['line']
    action,stats=client.choose(b,mode,5,budget)
    cost=Counter()
    add_cost(cost,stats)
    root=dict(cost)
    next_board=child(b,action)
    replies=client.legal(next_board)
    branches={}
    for m in replies:
        r=analyze_reply(child(next_board,m),client,mode)
        cost.update(r['cost'])
        branches[m]=r
    robust=(all(r['passed'] for r in branches.values()) if replies else next_board.is_checkmate())
    exact=line_check(b,line,action,branches)
    hidden=exact and not robust
    refuted=any(x is None for x in truth.values())
    missed=sorted(u for u,x in branches.items() if not x['passed'])
    case=[]
    if hidden:
        check(action==line[0] and missed)
        failed=branches[missed[0]]
        case=[action,missed[0],failed['action']]
        if failed['bad']:
            case.append(failed['bad'][0])
        for u,x in branches.items():
            if x['passed']:
                check(truth[u] is not None)
    cheaper=[]
    if exact:
        for other in select(branches,line[1]):
            r=branches.get(other)
            cheaper.append(dict(queried=int(bool(r)),found=int(bool(r) and not r['passed']),
                                visits=r['cost']['visits'] if r else 0))
    return dict(line=int(exact),robust=int(robust),hidden=int(hidden),opposite=int(robust and not exact),
                refuted=int(hidden and refuted),execution=int(hidden and not refuted),
                first=action,root=root,cost=dict(cost),proof=stats['proof'],cheaper=cheaper,case=case,
                defenses=len(branches),second=sum(x['final'] for x in branches.values()),
                branches=branches)


def replay_case(puzzle,client,mode,result):
    if not result['hidden']:
        return
    moves=result['case']
    b=chess.Board(puzzle['fen'])
    check(client.choose(b,mode,5)[0]==moves[0])
    b.push_uci(moves[0])
    b.push_uci(moves[1])
    check(client.choose(b,mode,3)[0]==moves[2])
    if moves[2]=='-':
        check(b.is_game_over())
        return
    b.push_uci(moves[2])
    if len(moves)==3:
        check(b.is_stalemate())
    else:
        b.push_uci(moves[3])
        check(not finish(b.fen()))
        check(client.choose(b,mode,1)[0]=='-')

