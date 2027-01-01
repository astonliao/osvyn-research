"""Publish only one development example and aggregate test curves."""
import json
from pathlib import Path
import sys
import chess
from source import check
from train import read
from certificate import validate
from plans import METHODS


def demo(p):
    doc=read(p/'example.json')
    validate(**doc)
    plan=doc['plan']
    b=chess.Board(doc['fen'])
    b.push_uci(plan[''])
    lines=[]
    for r in sorted(m.uci() for m in b.legal_moves):
        v=b.copy()
        route=[]
        def step(move):
            label=v.san(chess.Move.from_uci(move))
            v.push_uci(move)
            pieces=[v.piece_at(i).unicode_symbol() if v.piece_at(i) else '' for i in range(64)]
            route.append(dict(last=move,label=label,cells=pieces,mate=v.is_checkmate()))
        step(r)
        reply=plan['']+r
        z=plan[reply]
        step(z)
        if not v.is_checkmate():
            moves=list(v.legal_moves)
            check(len(moves)==1)
            g=moves[0].uci()
            step(g)
            step(plan[reply+z+g])
        check(v.is_checkmate())
        lines.append(route)
    return lines


def build(root):
    report=read(root/'test-plans.json')['main']
    extra=read(root/'controls.json')['main']
    curves=[report['methods'][k]['by_budget'] for k in METHODS]
    curves.extend(extra['arms'][k]['curve'] for k in ['standard','learned_order'])
    return PAGE.replace('__DATA__',json.dumps(dict(paths=demo(root),curves=curves),separators=(',',':')))


PAGE="""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Cover every reply · Osvyn Research</title>
<style>
*{box-sizing:border-box}body{font:16px/1.5 system-ui;background:#f7f6ef;color:#122e30;margin:auto;max-width:1050px;padding:24px clamp(16px,5vw,64px)}
header{font-weight:650;letter-spacing:.04em;font-size:14px;padding-bottom:12px;border-bottom:2px solid}
h1,h2{font:normal clamp(36px,5vw,58px)/1.04 Georgia;letter-spacing:-.025em;margin:28px 0 14px}h2{font-size:32px}
p{max-width:68ch}button{background:#f7f6ef;border:1px solid #778f8a;border-radius:5px;font:inherit;padding:10px 14px;margin:3px 4px 3px 0;color:#152f30;cursor:pointer}
button[aria-pressed=true]{background:#085751;color:white}button:disabled{opacity:.53;cursor:default}
.layout{display:grid;grid-template-columns:1fr 1fr;gap:30px;align-items:center;margin:26px 0 38px}
#board{display:grid;grid-template-columns:repeat(8,1fr);border:3px solid #163d40;aspect-ratio:1;container-type:inline-size}
.sq{background:#ede3c9;display:flex;align-items:center;justify-content:center;font:10cqw/1 "Apple Symbols","DejaVu Sans",serif;position:relative;color:#071719}
.dark{background:#7eaaa2}.from{background:#deb46c}.to{background:#ffdf75}
.coord{font:600 2.5cqw/1 system-ui;position:absolute;bottom:1px;left:2px}
#caption{font-weight:680}.light{color:white;text-shadow:-1px 0 #122e30,1px 0 #122e30,0 -1px #122e30,0 1px #122e30}
aside{background:#dcece4;border-left:4px solid #126054;padding:15px;margin-top:15px}section{border-top:2px solid}
label{font-weight:600;display:block}input{width:100%;accent-color:#085751;height:32px;cursor:pointer}
.row{display:grid;grid-template-columns:minmax(105px,32%) 1fr 48px;align-items:center;gap:8px;margin:11px 0;font-size:14px}
.row b{text-align:right;font-variant-numeric:tabular-nums}.track{height:13px;background:#dde2db}.bar{height:100%;background:#56808a}.best{background:#006557}
small{display:block;color:#4f5d5c;margin:14px 0} @media(max-width:690px){.layout{grid-template-columns:1fr;gap:18px}h1{font-size:39px}.row{font-size:13px}}
</style>
<header>OSVYN RESEARCH &nbsp; / &nbsp; SEARCH AUDIT</header>
<h1>Can the answer survive every reply?</h1>
<p>White just moved the bishop from g5 to f6 with check. The published line continues with the black rook taking that bishop. Two other replies are legal. Choose one and follow the verified answer.</p>
<div class="layout"><div id="board" role="img"></div><div>
<b>Black’s first defense</b><div id="options"></div>
<p id="caption" aria-live="polite"></p>
<div><button id="back">Previous</button><button id="next">Next move</button></div>
<aside id="explain"></aside>
<small>Development row 267 of the ChessBench puzzle file, indexed from zero. Gold squares show the last move. This is a verified line explorer.</small></div></div>
<section><h2>Would a different search budget change the winner?</h2>
<p>All 140 held-out puzzles, each tried with three seed settings. A success requires a complete answer against all legal replies. Each expansion examines a new position in one initial search.</p>
<label>Expansion limit · <output id="n"></output> of 96<input id="cap" type="range" min="1" max="96" value="16"></label>
<div id="plot"></div><aside id="leader" aria-live="polite"></aside>
<small>Results count 420 attempts per method. Deterministic controls repeat. These are 140 puzzle positions from 112 opening groups. Starred controls were added after the test to check conventional proof-number initialization. Equal expansion counts can have different time costs.</small></section>
<script>
const data=__DATA__,el=id=>document.getElementById(id)
let branch=0,ply=0
const names=['Learned + proof','Fixed + proof','Delayed proof no.','Depth first','Learned depth first','Proof number *','Learned order *']
function draw(){
 const path=data.paths[branch],x=path[ply]
 const tiles=[]
 for(let rank=7;rank>=0;rank--)for(let file=0;file<8;file++){
  const coord='abcdefgh'[file]+(rank+1),piece=x.cells[8*rank+file]
  const mark=x.last.slice(0,2)===coord?' from':x.last.slice(2)===coord?' to':''
  const side=piece&&piece.codePointAt(0)<=9817?' light':''
  tiles.push('<div class="sq'+((rank+file)%2?'':' dark')+mark+'"><span class="'+side+'">'+piece+'</span><span class="coord">'+coord+'</span></div>')
 }
 el('board').innerHTML=tiles.join('')
 el('board').setAttribute('aria-label','After '+x.label+' on '+x.last.slice(2)+(x.mate?' checkmate':''))
 el('caption').textContent=(ply%2?'White':'Black')+' played '+x.label+' · '+(ply+1)+' of '+path.length
 el('back').disabled=ply===0
 el('next').disabled=ply===path.length-1
 el('explain').textContent=(path[0].last==='f8f6'?'This is the recorded defense. ':'The original line contains no answer for this reply. ')+(x.mate?'White has delivered checkmate.':'Follow the remaining moves to check the finish.')
 Array.from(el('options').children).forEach((b,i)=>b.setAttribute('aria-pressed',String(branch===i)))
}
data.paths.forEach((p,i)=>{const b=document.createElement('button');b.textContent=p[0].label;b.onclick=()=>{branch=i;ply=0;draw()};el('options').appendChild(b)})
el('back').onclick=()=>{ply--;draw()}
el('next').onclick=()=>{ply++;draw()}
function chart(){
 const n=+el('cap').value,counts=data.curves.map(c=>c[n-1]),best=Math.max(...counts)
 el('n').textContent=n
 el('plot').innerHTML=counts.map((y,i)=>'<div class="row"><span>'+names[i]+'</span><div class="track"><div class="bar'+(y===best?' best':'')+'" style="width:'+100*y/420+'%"></div></div><b>'+y+'</b></div>').join('')
 const who=names.filter((_,i)=>counts[i]===best)
 el('leader').textContent=best===0?'No method has completed a proof at this limit.':who.join(' and ')+(who.length>1?' tie at ':' leads with ')+best+' of 420 verified answers.'
}
el('cap').oninput=chart
draw();chart()
</script></html>
"""
if __name__=='__main__':
    Path(sys.argv[1]).write_text(build(Path(__file__).resolve().parent))

