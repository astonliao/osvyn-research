"""Rebuild the complete puzzle inventory and a split that keeps related histories together."""
from collections import Counter
from pathlib import Path
import base64
import csv
import hashlib
import io
import json
import os
import sys
import urllib.request
import chess
import chess.pgn

DATA='https://storage.googleapis.com/searchless_chess/data/puzzles.csv'
HEADER='https://raw.githubusercontent.com/Disservin/chess-library/19b1ba5988df79135383892bd9c5131a7d2ce7b8/include/chess.hpp'
PINS={'puzzles.csv':(DATA,'099d54e681a07b9e82b4462aaf5436a6e833edc6f56b92ea7c2d2413f7efbe48'),
      'chess.hpp':(HEADER,'8fe32a50b9a4ceab155ed357230679067d9331867dc433b126631f3360b20a26')}


def check(x,msg='inconsistent observation'):
    if not x:
        raise ValueError(msg)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def save(p,value):
    p.write_text(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n')


def acquire(root):
    root.mkdir(parents=True,exist_ok=True)
    for name,(url,h) in PINS.items():
        p=root/name
        if p.exists():
            raw=p.read_bytes()
        else:
            with urllib.request.urlopen(url,timeout=60) as response:
                check(response.status==200 and response.url.startswith('https://'))
                raw=response.read(6_000_000)
        check(sha(raw)==h,'source changed')
        if name=='puzzles.csv':
            check(len(raw)==4705735 and base64.b64encode(hashlib.md5(raw).digest())==b'JcDtSEK9X/XlB/AMoptNUw==')
        if not p.exists():
            p.write_bytes(raw)
    print('Both upstream digests confirmed',flush=True)


def key(b):
    normal=b if b.turn else b.mirror()
    def strip(board):
        return ' '.join(board.fen().split()[:4])
    if normal.castling_rights:
        return strip(normal)
    return min(strip(normal),strip(normal.transform(chess.flip_horizontal)))


def groups(records):
    parent={}
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x
    link={}
    for r in records:
        x=r['opening']
        parent.setdefault(x,x)
        for k in r['keys']:
            y=link.setdefault(k,x)
            u,v=sorted([find(x),find(y)])
            parent[v]=u
    owners={}
    for r in records:
        group=sha(find(r['opening']).encode())
        z=int(group,16)%10
        part='fit' if z<3 else 'dev' if z<5 else 'test'
        r.update(group=group,part=part)
        for k in r['keys']:
            check(owners.setdefault(k,group)==group)
    return len(set(owners.values()))


def parse(path):
    rows=[]
    counts=Counter()
    ids=set()
    mismatches=0
    with path.open(encoding='utf8',newline='') as src:
        for i,x in enumerate(csv.DictReader(src)):
            check(x['PuzzleId'] not in ids,'duplicate puzzle identifier')
            ids.add(x['PuzzleId'])
            game=chess.pgn.read_game(io.StringIO(x['PGN']))
            check(game and not game.errors)
            b=game.end().board()
            declared=chess.Board(x['FEN'])
            check(declared.is_valid() and b.is_valid())
            if b.fen()!=declared.fen():
                mismatches+=1
                check(b.fen().split()[:4]==declared.fen().split()[:4],'position mismatch')
            opening=' '.join(m.uci() for m in list(b.move_stack)[:6])
            moves=x['Moves'].split()
            check(len(moves)>=2 and len(moves)%2==0 and opening)
            states=[]
            for m in moves:
                states.append(b.fen())
                b.push_uci(m)
            states.append(b.fen())
            if b.is_checkmate():
                counts[len(moves)]+=1
            if len(moves)==4 or (len(moves)>=6 and b.is_checkmate()):
                h=3 if len(moves)==4 else 5
                rows.append(dict(index=i,opening=opening,length=len(moves),horizon=h,
                                 fen=states[-h-1],line=moves[-h:],keys=sorted({key(chess.Board(t)) for t in states})))
            if (i+1)%2000==0:
                print('Legal game histories',i+1,flush=True)
    check(len(ids)==10000 and sum(v for k,v in counts.items() if k>=6)==343 and counts[6]==286)
    return rows,dict(total=len(ids),mate=dict(counts),clocks=mismatches)


def prepare(root,folder):
    os.umask(0o077)
    check(chess.__version__=='1.11.2')
    acquire(root)
    folder.mkdir(parents=True,exist_ok=False)
    rows,info=parse(root/'puzzles.csv')
    count=groups(rows)
    summary={}
    for label in ('fit','dev','test'):
        selected=[x for x in rows if x['part']==label and (label=='fit' or x['length']>4)]
        save(folder/(label+'.json'),selected)
        summary[label]={}
        for field,n in [('short',4),('main',6),('transfer',8)]:
            seq=[x for x in selected if min(8,x['length'])==n]
            summary[label][field]=dict(positions=len(seq),groups=len({r['group'] for r in seq}))
        summary[label]['digest']=sha((folder/(label+'.json')).read_bytes())
    reserved=sorted({k for r in rows if r['part']!='fit' for k in r['keys']})
    save(folder/'blocked.json',reserved)
    save(folder/'inventory.json',dict(info,groups=count,openings=len({r['opening'] for r in rows}),
                                      blocked=len(reserved),split=summary))
    print('Verified tactical boards and opening separation',count,flush=True)


if __name__=='__main__':
    prepare(*map(Path,sys.argv[1:]))

