"""Generate a self-contained decision viewer using only the reproduced, verified aggregates."""
import json
from pathlib import Path
import sys

CASES = dict(
    add_related='A new crop goes into the same split',
    rename_other_item='Another example gets a new name',
    move_outside='An unrelated group changes split',
    add_outside='An unrelated source arrives',
    remove_other_item='An unrequested sibling leaves',
    revoke_outside='Another source loses permission',
    new_train_sibling='A renamed sibling enters training',
    nested_validation='A second-generation crop enters validation',
    new_parent='A requested crop changes parent',
    link_train_item='A training row is linked to this source',
    partial_revocation='One of two required sources loses permission',
    missing_request='One requested example disappears')
METHODS = dict(
    preflight='Check once at planning',
    snapshot='Reject every new version',
    item='Recheck selected rows and grants',
    scan='Rebuild all source groups',
    indexed='Look up related rows in the index')


def view(folder):
    data = json.loads((folder/'result.json').read_text())
    if data != json.loads(Path(__file__).with_name('reference.json').read_text()):
        raise ValueError('Only show a verified run')
    table = {}
    for k in CASES:
        entry = {}
        for method in METHODS:
            raw = data['results'][method]['families'][k]
            if raw['total']!=16 or raw['eligible'] not in (0,16):
                raise ValueError('Unexpected family size')
            entry[method] = {name:int(raw[name]) for name in
                             ('eligible','complete','released','incorrect','false_block','calls')}
        table[k] = entry
    html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Can the review go ahead? · Osvyn</title>
<style>
*{box-sizing:border-box}body{background:#f6f5f0;color:#17343b;font:16px/1.55 system-ui;max-width:1000px;margin:0 auto;padding:36px 5vw}
header{display:flex;justify-content:space-between;border-bottom:1px solid #aebcbd;padding-bottom:20px;color:#21574f}
h1{font-size:clamp(42px,6vw,68px);max-width:740px;letter-spacing:-.055em;line-height:1.03;margin:.65em 0 .4em}
h2{font-weight:580;letter-spacing:-.035em}p{max-width:72ch}
section{color:#f5faf3;background:#153d40;padding:25px;border-radius:12px;margin:32px 0 10px}
select{display:block;font:inherit;font-weight:550;border-radius:7px;padding:12px 8px;width:100%;color:#17343b;margin-top:10px}
select:focus-visible{outline:3px solid #f4b589}
#decision{font-size:1.2rem;color:#a3e6ce;margin-bottom:0}
.frame{overflow:auto;border-radius:10px;border:1px solid #cee0d8;background:white}
table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap}td,th{padding:14px;border-bottom:1px solid #dfe7e4}
td:first-child,th:first-child{text-align:left}th{font-size:14px}tr:last-child{background:#def4e9}td.warn{color:#9a341b;font-weight:650}
small{display:block;color:#52676b;padding:8px 0}
</style>
<header><strong>Osvyn Research</strong><span>Review handoffs</span></header>
<main><h1>Can the review go ahead?</h1>
<p>Two recordings are ready for review. While the request waits, the dataset changes. A tool may also lose its reply. Which checks keep the wrong examples out of the queue and let valid work continue?</p>
<section><label for="scenario">Change after planning</label>
<select id="scenario"></select><p id="decision" aria-live="polite"></p></section>
<small>Each choice covers four different source pairs and four response patterns. These 16 cases have equal weight. The edits and communication failures are simulated.</small>
<div class="frame"><table><thead><tr><th>Check</th><th>Correct / 16</th><th>Wrongly queued</th><th>Wrongly blocked</th><th>Tool calls</th></tr></thead>
<tbody id="body"></tbody></table></div>
<p id="lesson"></p>
<h2>One recording, two names</h2>
<p>In the worked example, a test frame from <b>run03</b> is waiting for review. A new training item called <b>export-19</b> lists the same parent. Comparing only the selected frame misses the new conflict. An earlier queue receipt also needs a follow-up. The tool flags it and cannot recall an external copy.</p>
<p>Try the first option in the menu. When the incoming crop belongs in the same split, invalidating every pending task would block permitted work.</p>
<small>Real local processes and SQLite writes. Source groups based on archive metadata. No transfers, live permissions or customer outcomes. An incomplete source history can hide a conflict from every policy.</small></main>
<script>"""
    html += 'const table='+json.dumps(table)+',cases='+json.dumps(CASES)+',methods='+json.dumps(METHODS)+';\n'
    html += """const select=document.getElementById('scenario')
for(const [key,value] of Object.entries(cases))select.add(new Option(value,key))
function render(){
 const data=table[select.value],area=document.getElementById('body')
 area.replaceChildren()
 const ok=data.indexed.eligible>0
 document.getElementById('decision').textContent=ok?'The request is still valid. Queue it once.':'Stop the whole request for review.'
 for(const [key,name] of Object.entries(methods)){
  const r=area.insertRow(),a=data[key]
  for(const [index,value] of [name,a.complete,a.incorrect,a.false_block,a.calls].entries()){
   const cell=r.insertCell();cell.textContent=value
   if((index===2||index===3)&&value)cell.className='warn'
  }
 }
 document.getElementById('lesson').textContent=ok?'A new dataset version alone cannot tell you which work is still valid.':data.item.incorrect?'The selected rows passed their own checks. Looking at the rest of the source group changes the decision.':'The request itself changed or lost permission. Checking the selected rows catches this case.'
}
select.value='new_train_sibling';select.onchange=render;render()
</script></html>"""
    (folder/'casebook.html').write_text(html,encoding='utf-8')


if __name__=='__main__':
    view(Path(sys.argv[1]))
