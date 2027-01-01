"""Reconstruct the failed assignment and its minimum repair without using labels."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from groups import repair,verify
from reader import digest,require
from related import compare,components

BASE = [0]*256+[1]*64+[2]*164


def label_groups(n,edges):
    labels = [-1]*n
    for key,block in enumerate(components(n,edges)):
        for i in block:
            labels[i] = key
    return labels


def parity(partition,blocks):
    forced = [0]*3
    flex = []
    for block in blocks:
        c = Counter(partition[i] for i in block)
        best = [i for i in c if c[i]==max(c.values())]
        if len(best)==1:
            forced[best[0]] += len(block)
        else:
            flex.append(len(block))
    different = any((partition.count(i)-v)%2 for i,v in enumerate(forced))
    return dict(forced=forced,tied_sizes=dict(Counter(flex)),excludes_bound=bool(different and
                all(n%2==0 for n in flex)))


def profile(partition,blocks,links):
    sizes = [[sum(partition[i]==k for i in block) for k in range(3)] for block in blocks]
    return dict(crossing_links=sum(partition[i]!=partition[j] for i,j in links),
                mixed_groups=sum(sum(n>0 for n in row)>1 for row in sizes),
                by_split=[sum(row[k]>0 for row in sizes) for k in range(3)],
                evaluation_exposed_to_fit=sum(row[2] for row in sizes if row[0]),
                development_exposed_to_fit=sum(row[1] for row in sizes if row[0]))


def prepared(cache, fresh=False):
    report,local,strong = compare(cache)
    if fresh:
        from native import collect
        collect(cache,cache.root,local)
    raw = (cache.root/"native-private.json").read_bytes()
    record = json.loads(raw)
    links = {(i,j) for i,j,_,_ in record["edges"]}
    require(local<=links and report["original_stop"]>0,"failed original assignment not reproduced")
    exact = {tuple(p) for p in record["exact_support"]}
    require(exact<=links and {tuple(p) for p in record["exact_signal"]}<=links,"missing exact pair")
    def native_stats(pairs):
        rows = [(d,c) for i,j,d,c in record["edges"] if (i,j) in pairs]
        require(len(rows)==len(pairs) and rows,"missing comparison")
        distances,cos = zip(*rows)
        return dict(pairs=len(rows),exact_support=len(exact & pairs),minimum_all_plane_cosine=min(cos),
                    zero_difference=distances.count(0),max_support_change=max(distances),
                    median_support_change=float(np.median(distances)),support_positions=4*155*240*240,
                    lower_than_98=sum(t<.98 for t in cos))
    result = repair(BASE,links)
    verification = verify(BASE,links,result)
    blocks = components(484,links)
    groups = label_groups(484,links)
    part = result.pop("assigned")
    before = profile(BASE,blocks,links)
    after = profile(part,blocks,links)
    require(not after["mixed_groups"] and not after["crossing_links"],"related cases cross a split")
    labels = dict(assigned=part,family=groups)
    h = hashlib.sha256()
    for i in range(484):
        for kind in ("x","y"):
            h.update(cache.get(i,kind).tobytes())
    report.update(assignment=result,proof=parity(BASE,blocks),before=before,after=after,
        independent_check=verification,grid_digest=h.hexdigest(),native_digest=digest(raw),
        groups_by_size=dict(Counter(map(len,blocks))),total_edges=len(links),added_edges=len(links-local),
        strongest_native=native_stats(strong),all_native=native_stats(links),
        complete_signal_equal=len(record["exact_signal"]),assignment_digest=digest(json.dumps(labels,sort_keys=True).encode()))
    pin = Path(__file__).with_name("screen.json")
    if pin.is_file():
        require(json.loads(json.dumps(report))==json.loads(pin.read_text()),"changed cohort or input cache")
    return report,labels


def read_assignment(folder):
    labels = json.loads((folder/"parts-private.json").read_text())
    check = json.loads((folder/"screen.json").read_text())
    require(digest(json.dumps(labels,sort_keys=True).encode())==check["assignment_digest"],"modified assignment")
    return labels


def indices(assignment,k):
    return [i for i,g in enumerate(assignment["assigned"]) if g==k]

