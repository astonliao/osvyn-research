"""Replay the rejected check and an explicitly exploratory denominator comparison."""
import json
from itertools import accumulate
import pathlib
import sys
import random
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from froc import curve,inventory

BUDGETS = [0.125,0.25,0.5,1,2,4,8]


def score(profiles, steps):
    expected = [str(i) for i in range(len(profiles))]
    # These rows are sampled from a roster already reconciled during conversion.
    reports = [(str(i),True) for i in range(len(profiles))]
    size = inventory(expected,reports)
    hits = [0]*steps
    fp = [0]*(steps+1)
    positives = total = 0
    for n, tp_bins, fp_bins in profiles:
        positives += int(n>0)
        total += n
        for rank in tp_bins:
            hits[rank] += 1
        for rank in fp_bins:
            fp[rank] += 1
    if sum(fp) <= max(BUDGETS)*size:
        raise ValueError('insufficient retained upper tail for this bootstrap sample')
    counts = list(accumulate(fp))[:-1]
    complete = curve(counts,hits,size,total,BUDGETS)
    inferred = curve(counts,hits,positives,total,BUDGETS)
    return complete,inferred,positives


def replay(d):
    size, refs, marks, tp, fp = d['totals']
    rows = d['profiles']
    if (size, refs, marks, tp, fp)!=(888,1186,551065,1120,548420):
        raise ValueError('control rejected')
    if len(rows)!=size or sum(row[0] for row in rows)!=refs:
        raise ValueError('incomplete profile set')
    actual, inferred, positive = score(rows,d['steps'])
    # Independent direct budget check at the known roster count.
    for budget,value in zip(BUDGETS,actual):
        correct = 0
        for k in range(d['steps']):
            false = sum(t<=k for _,_,bins in rows for t in bins)
            if false<=888*budget:
                correct = sum(t<=k for _,bins,_ in rows for t in bins)
        if value!=correct/1186:
            raise AssertionError('reference disagreement')
    rng = random.Random(617)
    draws = [[] for _ in BUDGETS]
    for _ in range(1000):
        x,y,_ = score(rng.choices(rows,k=size),d['steps'])
        for seq,a,b in zip(draws,x,y):
            seq.append(a-b)
    table = []
    for j,budget in enumerate(BUDGETS):
        s = sorted(draws[j])
        table.append(dict(fp_per_scan=budget,roster=round(actual[j],7),inferred=round(inferred[j],7),
                          delta_ci=[round(v,7) for v in [actual[j]-inferred[j],s[24],s[974]]]))
    return dict(original_expected=548420,original_actual=d['original'],
                primary_accepted=d['original']==548420,excluded_unknown=d['unknown'],
                ignore_unknown_fp=d['omitted'],direct_square_fp=fp,roster=size,with_findings=positive,
                exploratory_only=table)


if __name__=='__main__':
    path = pathlib.Path(__file__).with_name('counts.json')
    print(json.dumps(replay(json.loads(path.read_text())),indent=2,sort_keys=True))
