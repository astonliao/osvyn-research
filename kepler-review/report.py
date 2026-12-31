"""Render the private, offline inspection page from an evaluated run."""
import json
from pathlib import Path
import numpy as np
import data


def render(folder):
    fit = folder/'fit'
    results = json.loads((fit/'results.json').read_text())
    secondary = json.loads((data.ROOT/'labels.json').read_text())['calibration']
    def chart_label_rows():
        marks = []
        for k,label in [('disagreement','Model vs existing label'),('class_percentile','Within each class'),
                        ('uncertainty','Most uncertain first'),('weak_snr','Weakest signal first')]:
            record = secondary['queues'][k]
            proportion = 100*record['flagged']/secondary['eligible']['flagged']
            marks.append(f"""<tr><td>{label}</td><td><span class="bar" style="--w:{proportion}%"></span>
                {record['flagged']}</td><td>{record['to_candidate']}</td><td>{record['from_candidate']}</td>
                <td>{record['matched']}</td></tr>""")
        return ''.join(marks)
    diag = json.loads((fit/'diagnostic.json').read_text())
    train = json.loads((fit/'training.json').read_text())
    stat = results['events']['ensemble']
    n = results['test']['stars']
    modes = {'holm':'Osvyn · separate cuts','shared':'Shared threshold',
             'bonferroni':'Bonferroni · separate cuts','empirical':'Pooled empirical','fixed':'Fixed 95%'}
    rows = []
    for k,name in modes.items():
        r = results['policies'][k]
        auto = r['automatic']
        rows.append(f"""<tr><td>{name}</td><td><span class="bar" style="--w:{100*r['review']['n']/n}%"></span>{r['review']['n']}</td>
            <td>{auto['missed_candidates']}</td><td>{auto['false_promotions']}</td><td>{auto['wrong']} / {auto['n']}</td></tr>""")
    cases = []
    lookup = {x['row']:x for x in results['failure_rows']}
    with np.load(fit/'test.npz') as z:
        for i,(key,label,global_view,local_view,_) in enumerate(data.read(folder/'curves','test')):
            if i not in lookup:
                continue
            if not np.array_equal(z['ids'][i],key) or label!=lookup[i]['truth']:
                raise ValueError('Case order differs')
            cases.append(dict(lookup[i],key=list(key),curve=global_view.round(4).tolist(),
                              local=local_view.round(4).tolist(),votes=z['p'][:,i].tolist()))
    cases.sort(key=lambda x:-abs(x['p']-.5))
    diagnostic = diag['results']['ensemble']['accuracy']['change']
    fmt = lambda x:f'{x*100:+.2f}'
    archive = train['archived']
    overlap = archive['overlap']['train_test'][0]
    html = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Kepler review · Osvyn Research</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:40px 5vw;max-width:1100px;background:#f6f6f2;color:#142a31;font:16px/1.5 system-ui}
h1,h2{letter-spacing:-.035em;line-height:1.05;font-weight:560}h1{font-size:clamp(38px,6vw,72px);margin:.6em 0 .4em;max-width:840px}
h2{font-size:30px;margin:1.5em 0 .7em}header{display:flex;justify-content:space-between;padding-bottom:17px;border-bottom:1px solid #adbfba;color:#085952}
b{font-weight:630}p{max-width:76ch}small,footer{color:#466266}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(195px,1fr));gap:1px;background:#36585c;border-radius:16px;overflow:hidden;margin:28px 0}
.cards div{background:#113b3e;color:#e9fffa;padding:23px}.cards b{display:block;font-size:39px;color:#adf8dc;font-weight:480}
table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}td,th{padding:13px 11px;border-bottom:1px solid #d4dfda}
td:first-child,th:first-child{text-align:left}th{font-size:13px;color:#466266}.policies tr:nth-child(4){background:#daf3e8}.ranking tr:first-child{background:#daf3e8}
.bar{position:relative;display:inline-block;width:125px;margin-right:10px;height:9px;background:#dbe4e0;border-radius:2px}
.bar:before{content:'';height:100%;display:block;width:var(--w);background:#158377}
.box{border-radius:12px;background:white;padding:20px;overflow:auto;border:1px solid #dce3df}
select{font:inherit;border:1px solid #8cacac;border-radius:6px;background:white;color:#142a31;padding:7px;max-width:100%}
svg{display:block;width:100%;height:168px;background:#f5f8f7;margin:8px 0 16px}
footer{font-size:14px;border-top:1px solid #acbeba;padding:16px 0;margin-top:42px}
@media(max-width:600px){body{padding:24px 4vw}.box{padding:12px}.cards{grid-template-columns:1fr 1fr}.cards div{font-size:14px;padding:12px}.cards b{font-size:29px}}
</style>"""
    html += f"""<header><b>Osvyn Research</b>Kepler · DR24</header>
<h1>Which stars still need a second look?</h1>
<p>Three networks classified {results['test']['n']:,} events from {n:,} unseen stars. Our proposed review rule failed its test. A simpler rule sent fewer stars to review and left fewer catalog disagreements in the automatic queue.</p>
<div class="cards"><div><b>{overlap:,}</b>test stars also present in the original training files</div><div><b>0</b>shared training and test stars after filtering</div>
<div><b>{100*stat['accuracy']:.1f}%</b>event label agreement</div><div><b>{stat['fn']+stat['fp']}</b>events classified incorrectly</div></div>
<h2>Workload and mistakes</h2>
<p>Each star gets one review slot, even with several events. A missed candidate has a positive catalog label. A false promotion has a negative label. Review counts describe routing only. We never assume a person would fix every error.</p>
<div class="box"><table><thead><tr><th>Policy</th><th>Stars for review</th><th>Misses</th><th>False promotions</th><th>Wrong auto stars</th></tr></thead>
<tbody class=policies>{''.join(rows)}</tbody></table></div>
<p>The highlighted pooled rule used a single observed error rate. It has no separate error guarantee for the two actions. Its performance on another population remains unknown. Our statistical rule could not clear candidate-bearing stars for automatic handling.</p>
<h2>Which existing labels merit review?</h2>
<p>In a separate retrospective check, each rule had 134 slots for 1,342 calibration stars. We could match 541 stars to a later catalog, and 42 of them had a different binary label. The model helped find 31 of those 42. The strongest alternative found 30.</p>
<div class="box"><table><thead><tr><th>Ranking</th><th>Differences</th><th>To candidate</th><th>From candidate</th><th>Matched</th></tr></thead>
<tbody class=ranking>{chart_label_rows()}</tbody></table></div>
<p>One extra difference is inconclusive. The paired interval ran from two fewer to five more. A different historical label can reflect a change in procedure. We cannot judge the 801 stars that lacked a unique match. This table uses the archived secondary study results. The separate live check is described in the study guide.</p>
<h2>Inspect a disagreement</h2>
<div class="box"><label>Held-out event &nbsp;<select id="case"></select></label>
<p id="detail"></p><small>Entire folded orbit · 2,001 bins</small><svg id="wide" role="img" aria-label="Global folded flux"></svg>
<small>Transit window · 201 bins</small><svg id="narrow" role="img" aria-label="Local folded flux"></svg>
<small>Normalized flux, lower means dimmer. Each view has its own vertical range. The vertical line marks the expected center. Scores are model outputs.</small></div>
<p>PC denotes a candidate, AFP an astrophysical false positive and NTP a non-transiting phenomenon. A model error means disagreement with a historic label. Real scientific status would require additional observations.</p>
<h2>Does sharing a star change the score?</h2>
<p>In a separate diagnostic we replaced {diag['swaps']:,} training examples with events from the same stars as the affected calibration subset, keeping class counts and training steps fixed. The mean per-star accuracy change on {diag['stars']} stars was <b>{fmt(diagnostic[0])} percentage points</b>. The paired 95% interval ran from {fmt(diagnostic[1])} to {fmt(diagnostic[2])}. This estimates a training-set substitution on that subset. It cannot quantify bias in another implementation.</p>
<footer>Osvyn Research · Local inspection only · Google AstroNet DR24 views from NASA Kepler · No uploads or telemetry</footer>
<script>const cases={json.dumps(cases,allow_nan=False)};</script>"""
    html += """<script>
const choose=document.getElementById('case'), ns='http://www.w3.org/2000/svg'
for (const [i,c] of cases.entries()) choose.add(new Option('KIC '+c.key[0]+' · '+c.key[1]+' · '+c.truth,i))
function chart(id,v) {
 const el=document.getElementById(id),lo=Math.min(...v),hi=Math.max(...v),w=el.clientWidth
 el.replaceChildren()
 const line=(d,s)=>{const path=document.createElementNS(ns,'path')
 path.setAttribute('d',d)
 path.setAttribute('fill','none')
 path.setAttribute('stroke',s)
 path.setAttribute('stroke-width','1.3')
 el.append(path)}
 line('M'+w/2+' 0V168','#d6ac79')
 line(v.map((p,i)=>(i?'L':'M')+(6+(w-12)*i/(v.length-1))+' '+(155-142*(p-lo)/(hi-lo||1))).join(' '),'#0b6965')
}
function draw() {
 const c=cases[choose.selectedIndex]
 document.getElementById('detail').textContent='Catalog '+c.truth+' · Model score '+(c.p*100).toFixed(1)+'% · '+(c.auto?'Automatic':'For review')+' · Individual scores '+c.votes.map(q=>(q*100).toFixed(1)+'%').join(', ')
 chart('wide',c.curve)
 chart('narrow',c.local)
}
choose.onchange=draw
window.addEventListener('resize',draw)
draw()
</script></html>"""
    (folder/'report.html').write_text(html,encoding='utf-8')


if __name__=='__main__':
    import sys
    render(Path(sys.argv[1]))
