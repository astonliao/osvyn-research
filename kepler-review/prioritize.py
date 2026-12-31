"""Rank whole sources for a second review using an existing label and a clean model score."""
import argparse
from bisect import bisect_left,bisect_right
from collections import defaultdict
import csv
from pathlib import Path
import route


def order(rows):
    # Validate every key before sorting and collapse multiple events only at the end.
    rows = list(rows)
    route.group(rows)
    per_label = defaultdict(list)
    entries = []
    for group,event,score,label in rows:
        d = (1-score) if label else score
        per_label[label].append(d)
        entries.append((group,event,score,label,d))
    for scores in per_label.values():
        scores.sort()
    by_group = defaultdict(list)
    for group,event,score,label,d in entries:
        scores = per_label[label]
        mid = (bisect_left(scores,d)+bisect_right(scores,d))/(2*len(scores))
        by_group[group].append((d,mid,-abs(score-.5)))
    # Match numeric IDs in this benchmark. Keep opaque IDs intact for other domains.
    def key(v):
        return (0,int(v),v) if v.isdecimal() else (1,v,v)
    names = ['disagreement','class_percentile','uncertainty']
    return {n:sorted(by_group,key=lambda g:(-max(r[j] for r in by_group[g]),key(g)))
            for j,n in enumerate(names)}


def rank(path,limit,output):
    ranks = order(route.table(path,True))
    if limit<1 or limit>len(ranks['disagreement']):
        raise ValueError('Specify a budget from one through the number of sources')
    with open(output,'x',newline='') as f:
        w = csv.writer(f)
        w.writerow(['rank',*ranks])
        for i in range(limit):
            w.writerow([i+1,*[v[i] for v in ranks.values()]])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('budget',type=int)
    parser.add_argument('new_output',type=Path)
    args = parser.parse_args()
    rank(args.input,args.budget,args.new_output)
