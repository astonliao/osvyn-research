"""Build the local inspection page from aggregate evidence only."""
import json
from pathlib import Path
import sys

def collect(root):
    def read(key):
        return json.loads((root/(key+'.json')).read_text())
    exact,formats,stress = map(read,['test','encoding','diagnosis'])
    display = {}
    for arm in ('sphere','multiview','axial'):
        values = formats['arms'][arm]
        variants = [exact['arms'][arm]]+[values[str(i)]['strict'] for i in [3,2,1,0]]+[values['2']['before']]
        display[arm] = [dict(hit=x['hit'],fp=x['actual_false'],kept=x['marks']) for x in variants]
    return json.dumps(dict(table=display,rows=stress['deletions'],rates=exact['rates']),separators=(',',':'))


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CT decision audit · Osvyn Research</title>
<style>
*{box-sizing:border-box}body{margin:auto;padding:28px max(5vw,16px);max-width:1000px;background:#f6f6ef;color:#122d33;font:17px/1.45 system-ui}header{font-weight:620;font-size:14px;border-bottom:2px solid;padding-bottom:14px;letter-spacing:.04em}
h1,h2{font:normal clamp(36px,5vw,60px)/1.07 Georgia;margin:35px 0 15px;letter-spacing:-.03em}h2{font-size:32px}p{max-width:64ch}
form{display:flex;gap:18px;flex-wrap:wrap;margin:30px 0}label{display:grid;gap:9px;font-weight:600;font-size:15px}
select,input{display:block;min-height:40px;font:inherit;accent-color:#006354}select{color:#15363f;background:white;border:1px solid #89a19c;padding:6px 12px;border-radius:4px}
article{border-top:1px solid #c4cac3;padding:16px 0}b{font-variant-numeric:tabular-nums}strong{font-size:24px}small{color:#475958;display:block;margin:6px 0}
.track{margin-top:8px;height:14px;background:#dde2db}.bar{height:100%;background:#42677a}article:first-child .bar{background:#00755f}
aside{background:#e2ece6;border-left:4px solid #006354;padding:18px;margin:12px 0 32px}section{border-top:2px solid;margin-top:36px}
#lead{font-size:21px}footer{font-size:14px;margin:32px 0}input{width:100%;cursor:pointer}option{font-size:16px}
</style>
<header>OSVYN RESEARCH &nbsp; / &nbsp; LUNA16</header>
<h1>How many marks get through?</h1>
<p>Three ways to sample the same CT candidates. Each filter faced the same 247 reference nodules on 178 held-out scans. Adjust the false-mark budget or round the scores and see which findings change.</p>
<form><label>False marks per scan<select id="rate"></select></label>
<label>Saved score<select id="format"><option>Full precision</option><option>3 decimals</option><option>2 decimals</option><option>1 decimal</option><option>Whole number</option><option>Cap first, then 2 decimals</option></select></label></form>
<div id="bars" aria-live="polite"></div>
<aside id="note"></aside>
<section><h2>How fragile is the lead?</h2>
<p>Exploratory stress test. Return to full precision and a budget of one false mark per scan. Remove the same scans from both methods and choose each cutoff again. The search finds the smallest lead possible for each number of removals.</p>
<label>Scans removed <output id="num"></output><input type="range" min="0" value="0" id="k"></label>
<aside aria-live="polite"><b id="lead"></b><p id="case"></p><div id="gate"></div></aside>
<small>The margin and three-point tests can have different worst sets. This deliberate selection measures sensitivity to missing records. It cannot estimate the probability that records go missing.</small></section>
<footer>Source · LUNA16 and LIDC-IDRI. Aggregate research only. No diagnosis or use in care. All calculations are local.</footer>
<script>
const data=__DATA__,el=id=>document.getElementById(id)
data.rates.forEach(r=>el('rate').add(new Option(String(r),String(r))))
el('rate').selectedIndex=3
function show(){
 const j=el('rate').selectedIndex, f=el('format').selectedIndex
 let html='',diff=[]
 for(const [key,name] of [['sphere','Spherical'],['multiview','Three planes'],['axial','Axial']]){
  const a=data.table[key][f], n=a.hit[j]
  diff.push(n)
  html+='<article><b>'+name+'</b> &nbsp; <strong>'+n+'</strong> / 247 · '+(100*n/247).toFixed(1)+'%'+
   '<div class="track"><div class="bar" style="width:'+100*n/247+'%"></div></div><small>'+a.fp[j]+' false marks · '+a.kept+' marks after the per-scan cap</small></article>'
 }
 el('bars').innerHTML=html
 el('note').textContent='Spherical minus three planes is '+(diff[0]-diff[1])+' hits. The budget allows up to '+Math.floor(data.rates[j]*178)+' false marks. Scores tied at a boundary stay together. Rounding can empty slots at the cap or leave some of the budget unused.'
}
function stress(){
 const x=data.rows[+el('k').value], v=x.lead.example
 el('num').textContent=x.removed+' of 178'
 el('lead').textContent='Worst lead in hits · '+x.lead.minimum
 el('case').textContent='One verified example gives '+v.sphere+' spherical hits and '+v.multiview+' three-plane hits on '+v.references+' remaining reference nodules.'
 el('gate').textContent=x.target.minimum>=0?'Every such removal preserves the three-point gain.':'Some removal of this size breaks the three-point gain.'
}
el('k').max=data.rows.length-1
el('k').oninput=stress
el('rate').onchange=el('format').onchange=show
show()
stress()
</script></html>
"""

if __name__=='__main__':
    root = Path(__file__).resolve().parent
    Path(sys.argv[1]).write_text(PAGE.replace('__DATA__',collect(root)))
