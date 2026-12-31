"""Fault matrix for a local tool service. Never executes external actions."""
import json
import pathlib
import sys
import tempfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from executor import setup, audit, execute, POLICIES
from stats import interval

FAMILIES = ('assign','adjudicate','flag','export-request','notify-reviewer',
            'record-vote','attach-reference','reopen')
FAULTS = {'clean': [], 'before':['before'], 'after':['after'],
          'twice':['after']*2, 'mixed':['before','after'], 'exhausted':['before']*3}


def family(root, policy, tool):
    records = []
    for name, schedule in FAULTS.items():
        path = root / f'{tool}-{policy}-{name}.db'
        setup(path)
        pending = []
        for tenant, code, payload in [('A','0','item1'),('A','1','item1'),
                                      ('A','2','item2'),('B','0','item1')]:
            req = dict(tool=tool, tenant=tenant, intent=code, payload=payload)
            pending.append((req, execute(path,req,policy,schedule)))
        for req, (ack,calls,ms) in pending:
            effects = audit(path, req)
            records.append(dict(fault=name, ack=int(ack), completed=int(ack and effects>0),
                                exactly_one_confirmed=int(ack and effects==1),
                                missing=int(effects==0), duplicates=max(0,effects-1),
                                false_success=int(ack and not effects), calls=calls, ms=ms))
    return records


def summarize(data):
    fields = ('ack','completed','exactly_one_confirmed','missing','duplicates','false_success','calls')
    totals = {k:sum(r[k] for r in data) for k in fields}
    return dict(totals, requests=len(data), max_calls=max(r['calls'] for r in data),
                mean_ms=round(sum(r['ms'] for r in data)/len(data),4))


def evaluate(ops):
    with tempfile.TemporaryDirectory() as tmp:
        blocks = {p:[family(pathlib.Path(tmp),p,tool) for tool in ops] for p in POLICIES}
    matrix = {}
    for p, groups in blocks.items():
        rows = sum(groups,[])
        matrix[p] = dict(overall=summarize(rows),
                         per_schedule={s:summarize([r for r in rows if r['fault']==s]) for s in FAULTS})
    diff = {}
    for p in POLICIES[:-1]:
        diff[p] = {}
        for key in ('exactly_one_confirmed','duplicates','calls','ms'):
            diff[p][key] = interval([sum(b[key]-a[key] for a,b in zip(old,new))/len(old)
                                     for old,new in zip(blocks[p],blocks['receipt'])])
    return dict(families=len(ops), policies=matrix, receipt_minus_other_per_request=diff)


if __name__=='__main__':
    ops = ['annotate'] if '--dev' in sys.argv else FAMILIES
    print(json.dumps(evaluate(ops),indent=2,sort_keys=True))
