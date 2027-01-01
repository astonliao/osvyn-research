"""Create a self-contained local review page. Never embeds third-party material in the repository."""
from pathlib import Path
import json,sys
from archive import check
from forensic import extract

HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>At the finish · Osvyn Research</title>
<style>
*{box-sizing:border-box}body{margin:auto;padding:4vh 5vw;color:#f3f5ed;background:#0e1b20;font:17px/1.5 system-ui;max-width:945px}
small,label{color:#b7ccd2}h1{font-size:clamp(2rem,5vw,3.6rem);line-height:1.1;letter-spacing:-.045em;margin:.45em 0}strong,a{color:#96e6d6}
section{border-top:1px solid #44575a;margin-top:1.2em;padding-top:1em}
button,select{font:inherit;color:#192730;background:#dcebe5;border:none;border-radius:.4em;margin:5px 3px 5px 0;padding:.45em;max-width:100%}
select{width:100%}svg{width:100%;display:block;background:#18292f;margin-top:.75em;border-radius:12px}
output{font-variant-numeric:tabular-nums}input{width:100%;accent-color:#96e6d6}
#out{min-height:2.8em}#status{color:#ffcf89}button:focus,select:focus{outline:3px solid #ffcc5e}
</style>
<small>OSVYN RESEARCH &nbsp; / &nbsp; TIMING AUDIT</small>
<h1>What did the clock see?</h1>
<p>Of 115 three-lap times, 51 use an inferred finish. Only <strong>flight 162</strong> could change which record leads under the missing-time model.</p>
<section><label for="leg">Inspect any of 483 lap endings</label>
<select id="leg"></select>
<button data-id="162-21">Contender</button><button data-id="47-21">Counter leader</button><button data-id="99-7">Edge case</button>
<h2 id="status"></h2>
<svg id="chart" viewBox="0 0 540 234" role="img" aria-label="Signed distance to the gate plane in the last 160 milliseconds"></svg>
<p id="facts"></p>
<small>Each dot represents a position in the recording. The dashed line marks the gate plane. The graph shows only the approach distance. The crossing test also checks width and height.</small></section>
<section><h2>How long could the missing tail be?</h2>
<p>This is a hypothetical delay for flight 162. The log ends before we can determine the result.</p>
<label for="delay">Extra time in milliseconds</label>
<input type="range" min="0" max="120" id="delay" value="0">
<output id="out" aria-live="polite"></output>
<p>With no extra delay, the supplemental rule gives 15.77018460 s. The fastest fixed time is 15.83033555 s. The two tie at 60.15095 milliseconds of extra delay. If the finish never occurred, 47 leads.</p></section>
<section><small>Local analysis of Swift time trials. Data by Elia Kaufmann, <a href="https://doi.org/10.5281/zenodo.7955278">racing supplement</a>, CC BY 4.0. Positions transformed to gate coordinates. No official race decision.</small></section>
<script>
const cases=__DATA__,el=id=>document.getElementById(id);
for(const c of cases)el('leg').add(new Option('Flight '+c.file+' · lap '+(c.k/7)+' · '+(c.measured?'recorded':'inferred'),c.file+'-'+c.k));
function draw(){
 const c=cases[el('leg').selectedIndex],d=Math.abs(c.x*100).toFixed(1);
 el('status').textContent=c.measured?'Recorded transition':'Inferred finish';
 el('facts').textContent='At '+c.t.toFixed(4)+' s the position was '+d+' cm '+(c.x<0?'before':'past')+' the plane. '+(c.plane===null?'No forward crossing inside the 1.45 m square appears in this leg.':'A forward crossing inside the 1.45 m square appears at '+c.plane.toFixed(5)+' s.');
 const floor=Math.min(-40,...c.path.map(p=>p[1])), top=Math.max(35,...c.path.map(p=>p[1]));
 const y=x=>19+168*(top-x)/(top-floor), xy=p=>[64+(p[0]+160)*2.79,y(p[1])].join(',');
 const label=(a,b,t)=>'<text x="'+a+'" y="'+b+'" fill="#cbdedc" font-size="17">'+t+'</text>';
 el('chart').innerHTML='<path d="M63 '+y(0)+'H518" stroke="#ffcf89" stroke-width="2" stroke-dasharray="6 4"/>'+label(6,y(0)+6,'0 cm')+label(4,192,Math.round(floor))+label(62,220,'−160 ms')+label(425,220,'endpoint')+'<polyline points="'+c.path.map(xy).join(' ')+'" stroke="#96e6d6" fill="none" stroke-width="2"/>'+c.path.map(p=>'<circle transform="translate('+xy(p)+')" r="4" fill="#96e6d6"/>').join('');
}
el('leg').onchange=draw;
for(const b of document.querySelectorAll('button'))b.onclick=()=>{el('leg').value=b.dataset.id;draw()};
function compare(){
 const d=+el('delay').value;
 el('out').textContent=d+' ms added gives '+(15.7701846+d/1000).toFixed(6)+' s. Flight '+(d<=60?'162':'47')+' leads if the finish is valid.';
}
el('delay').oninput=compare;
document.querySelector('button').click();compare();
</script></html>"""


def build(cache,folder):
    cases = extract(cache,folder)
    cert = json.loads((folder/'certificates.json').read_text())['triples']
    check(cert['fixed_leaders']==['47.1'] and float(cert['fixed_seconds'])==15.83033555)
    check(len(cases)==483 and len(cert['contenders'])==1 and cert['contenders'][0]['record']=='162.1'
          and float(cert['contenders'][0]['maximum_delay'])==.06015095)
    payload = json.dumps(cases,allow_nan=False,separators=(',',':'))
    check('<' not in payload)
    (folder/'inspect.html').write_text(HTML.replace('__DATA__',payload))
    print('Generated 483-case local timing viewer',flush=True)


if __name__=='__main__':
    build(Path(sys.argv[1]),Path(sys.argv[2]))
