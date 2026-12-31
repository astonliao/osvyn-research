"""Make an offline comparison from a completed replay, with no observation data embedded."""
import json
from pathlib import Path
import sys


def write(folder):
    raw = json.loads((folder/'sensitivity.json').read_text())
    ref = json.loads((folder/'test.json').read_text())
    demo = ref['metrics']['median16']['counterexample']
    curves = {key:{r['hits']:[r['false'],r['repeats'],round(r['false_per_day'],3),
                                 round(r['mean_delay'],1),r['median_delay']] for r in rows}
              for key,rows in raw['curves'].items()}
    prefix = json.loads((folder/'challenge.json').read_text())['leave_prefix_out']
    html = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>When an alert arrives · Osvyn Research</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:46px 5vw;max-width:1060px;background:#f7f7f3;color:#142a31;font:16px/1.55 system-ui}
header{display:flex;justify-content:space-between;color:#12685e;border-bottom:1px solid #aec3bc;padding-bottom:15px}
h1,h2{line-height:1.08;letter-spacing:-.04em;font-weight:580}h1{font-size:clamp(39px,6.1vw,69px);max-width:770px;margin:35px 0 20px}
h2{font-size:30px;margin-top:44px}p{max-width:76ch}.key{padding:24px;background:#123e40;color:white;border-radius:15px;margin-top:30px}
.key strong{color:#b3f0db;font-size:27px}input{width:100%;accent-color:#93dec6}button,select{font:inherit;border-radius:7px;padding:5px 13px;background:white;color:#124b40;border:1px solid #367768}
button{float:right;cursor:pointer}button:focus-visible{outline:3px solid #f6ca85}
.box{overflow:auto;background:white;border-radius:12px;border:1px solid #d0e0de;padding:12px;margin:12px 0}table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right;font-variant-numeric:tabular-nums}
td,th{padding:12px 10px;border-bottom:1px solid #d8e5df}td:first-child,th:first-child{text-align:left}th{font-size:14px;color:#466266}tr.ours{background:#e1f2eb}
.bar{width:90px;height:9px;background:#d8e4e0;display:inline-block;margin-right:8px;position:relative}.bar:before{content:"";display:block;height:100%;width:var(--w);background:#267967}
#note{color:#174d4b;font-size:18px;font-weight:600}small{color:#506166}svg{width:100%;display:block}
@media(max-width:500px){body{padding:22px 4vw}.box{padding:6px}.key{padding:16px}header{font-size:14px}.bar{width:55px}.key strong{font-size:21px}}
</style>
<header><b>Osvyn Research</b>SMAP · 53 channels</header>
<h1>How many false alerts would you accept?</h1>
<p>Every row below catches the same number of documented incidents. The method with fewer false alerts can also be slower. Move the target to see where the ranking changes.</p>
<div class="key"><button id="reset">Reset</button><label for="control">Incidents detected<br><strong id="target"></strong></label>
<input type="range" id="control" min="0" step="1"><span>Lower coverage</span><span style="float:right">Higher coverage</span></div>
<div class="box"><table><thead><tr><th>Method</th><th>False alerts</th><th>Per day¹</th><th>Repeats</th><th>Mean min</th><th>Median min</th></tr></thead><tbody id="rows"></tbody></table></div>
<small>¹ Per nominal channel-day. Mean and median time to the first alert include detected incidents only. Repeats are extra notifications during an already detected incident.</small>
<p id="note"></p>
<p>The original comparison targeted 47 events. Osvyn’s rule compared three kinds of forecast error. The persistence baseline won on the development mission among five controls. The adaptive LSTM comparison and other targets were examined afterward. Each threshold here was chosen retrospectively. No live mission is connected.</p>
<h2>Which channels change the result?</h2>
<label for="exclude">Remove channels beginning with </label><select id="exclude"></select>
<p id="effect"></p>
<small>Each comparison resets the target near 70% of the remaining event count. Prefixes are a sensitivity check. They may not represent physical sensor families.</small>
<h2>One alert arrived too late</h2>
<div class="box"><svg viewBox="0 0 640 170" role="img" aria-label="E-1 interval ends at 5030 before notice at 5032">
<rect x="36" y="78" width="450" height="32" rx="6" fill="#c1eadc"/>
<path d="M36 120H606" stroke="#7a9796"/><path d="M396 40V122M486 59V122" stroke="#226c63" stroke-width="2"/>
<path d="M516 20V122" stroke="#b15326" stroke-width="3"/>
<g font-size="18" fill="#183b3c"><text x="36" y="146">5,000</text><text x="385" y="35" text-anchor="end">Peak 5,024</text>
<text x="486" y="146" text-anchor="end">End 5,030</text><text x="529" y="32" fill="#a34025">Alert</text><text x="529" y="56" fill="#a34025">5,032</text>
<text x="55" y="100">Recorded incident</text></g></svg></div>
<p>The detector needs eight more observations to confirm a peak. The peak fell inside event E-1. The alert arrived two minutes after the label ended. Scoring the peak would have credited a 48th event. We counted 47.</p>
<small>Osvyn Research · Historical replay of Telemanom observations and archived forecasts · No deployment or agency endorsement</small>
<script>"""
    if (demo['channel'],list(demo['event']),demo['peak'],demo['decision'])!=('E-1',[5000,5030],5024,5032):
        raise ValueError('Unexpected displayed case')
    html += 'const curves='+json.dumps(curves)+',prefix='+json.dumps(prefix)+'\n'
    html += """const labels={median16:'Osvyn · median',persistence:'Persistence',lstm105:'LSTM · long',lstm8:'LSTM · short',adaptive_lstm:'Adaptive LSTM'}
const ctrl=document.getElementById('control'),choose=document.getElementById('exclude')
const targets=Object.keys(curves.median16).filter(n=>Object.values(curves).every(c=>c[n])).map(Number).sort((a,b)=>a-b)
ctrl.max=targets.length-1
function draw(){
 const n=targets[+ctrl.value]
 ctrl.setAttribute('aria-valuetext',n+' of 67 events')
 document.getElementById('target').textContent=n+' of 67 · '+(n/67*100).toFixed(1)+'%'
 const entries=Object.entries(curves).map(([key,c])=>[key,c[n]]).sort((a,b)=>a[1][0]-b[1][0])
 const max=Math.max(...entries.map(x=>x[1][0]),1)
 const area=document.getElementById('rows')
 area.replaceChildren()
 for(const [key,[total,extra,rate,delay,median]] of entries){
  const r=area.insertRow()
  if(key==='median16')r.className='ours'
  for(const value of [labels[key],total,rate.toFixed(3),extra,delay.toFixed(1),median])r.insertCell().textContent=value
  const bar=document.createElement('span')
  bar.className='bar'
  bar.style.setProperty('--w',100*total/max+'%')
  r.cells[1].prepend(bar)
 }
 document.getElementById('note').textContent='Fewest false alerts here · '+labels[entries[0][0]]+'. Shortest mean delay · '+labels[entries.sort((a,b)=>a[1][3]-b[1][3])[0][0]]+'.'
}
for(const s of Object.keys(prefix).sort())choose.add(new Option(s+'–',s))
function compare(){
 const {median16:a,persistence:b}=prefix[choose.value]
 document.getElementById('effect').textContent=a.hits===b.hits?'With '+a.hits+' of '+a.events+' incidents detected, Osvyn produced '+a.false+' false alerts and persistence produced '+b.false+'.':'One method could not reach this target.'
}
function reset(){ctrl.value=targets.indexOf(47);choose.value='E';draw();compare()}
document.getElementById('reset').onclick=reset
ctrl.oninput=draw
choose.onchange=compare
reset()
</script></html>"""
    (folder/'report.html').write_text(html,encoding='utf-8')


if __name__=='__main__':
    write(Path(sys.argv[1]))
