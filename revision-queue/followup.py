"""Post hoc diagnostic only. Keep the original budget and allocation by old label."""
from pathlib import Path
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from model import train, rank


def allocate(rows,fits):
    budget = len(rows)//10
    original = rank(rows,fits['rates'])[:budget]
    keep = [i for i in original if rows[i][0]=='1']
    fallback = [i for i in rank(rows,fits['weak']) if rows[i][0]=='0']
    revised = keep+fallback[:budget-len(keep)]
    if len(set(revised))!=budget or sorted(rows[i][0] for i in original)!=sorted(rows[i][0] for i in revised):
        raise AssertionError('allocation drift')
    return original,revised


def rerun(data):
    fits=train([k for k,n in data['train'].items() for _ in range(n)])
    for split in ['dev','test']:
        for j,policy in enumerate(['original','post_hoc']):
            chosen=[rows[i] for rows in data[split] for i in allocate(rows,fits)[j]]
            print(split,policy,len(chosen),'reviewed, starting FP',sum(s[0]=='0' for s in chosen),
                  'switches caught from candidate and FP',
                  [sum(s[0]==k and s[-1]=='1' for s in chosen) for k in '10'])


if __name__=='__main__':
    rerun(json.loads(Path(__file__).with_name('transitions.json').read_text()))
