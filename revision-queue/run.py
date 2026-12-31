"""Fit on one transition, choose on development stars, test on the next transition."""
from pathlib import Path
import sys
import random
import json
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from model import train, BASE, MODELS, report


def comparison(groups, fits):
    rows = sum(groups,[])
    changed = sum(x[-1]=='1' for x in rows)
    cand = sum(x[-1]=='1' and x[0]=='1' for x in rows)
    scores = {}
    if not changed:
        raise ValueError('no revisions')
    for name in BASE+MODELS:
        stats = sum((Counter(report(g,fits[name])) for g in groups),Counter())
        got = stats['caught']
        scores[name] = dict(caught=got, missed=changed-got, reviewed=stats['reviewed'],
                           precision=round(got/stats['reviewed'],6),recall=round(got/changed,6),
                           unknown_reviewed=stats['unknown_reviewed'],
                           candidate_hits=stats['from_candidate'],false_positive_hits=got-stats['from_candidate'])
    return dict(records=len(rows),changed=changed,unknown=sum(x[-1]=='?' for x in rows),
                candidate_switches=cand,false_positive_switches=changed-cand,scores=scores)


def evaluate(data):
    train_rows = [k for k,v in data['train'].items() for _ in range(v)]
    fits = train(train_rows)
    dev = comparison(data['dev'],fits)
    def pick(keys):
        return max(keys,key=lambda k:dev['scores'][k]['caught'])
    model,baseline = pick(MODELS),pick(BASE)
    result = dict(training=len(train_rows),train_changes=sum(x[-1]=='1' for x in train_rows),
                  train_unknown=sum(x[-1]=='?' for x in train_rows),omitted=data['ineligible'],
                  development=dev,model=model,baseline=baseline)
    if 'test' not in data:
        return result
    groups = data['test']
    test = comparison(groups,fits)
    paired = []
    for g in groups:
        delta = report(g,fits[model])['caught']-report(g,fits[baseline])['caught']
        paired.append((delta,sum(x[-1]=='1' for x in g)))
    rng = random.Random(617)
    values = []
    for _ in range(2000):
        diff,n = zip(*rng.choices(paired,k=len(paired)))
        if sum(n):
            values.append(sum(diff)/sum(n))
    values.sort()
    a,b = test['scores'][model],test['scores'][baseline]
    delta = (a['caught']-b['caught'])/test['changed']
    lower,upper = values[int(len(values)*.025)],values[int(len(values)*.975)-1]
    subgroups = {}
    for name in ('candidate','false_positive'):
        n = test[name+'_switches']
        if n:
            subgroups[name] = (a[name+'_hits']-b[name+'_hits'])/n
    passed = delta>=.05 and lower>0 and all(v>=-.10 or test[k+'_switches']<10 for k,v in subgroups.items())
    return dict(result,test=test,delta_ci=[round(i,6) for i in [delta,lower,upper]],
                subgroup_delta=subgroups,passed=passed,empty_draws=2000-len(values))


if __name__=='__main__':
    file = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('transitions.json')
    print(json.dumps(evaluate(json.loads(file.read_text())),sort_keys=True,indent=2))
