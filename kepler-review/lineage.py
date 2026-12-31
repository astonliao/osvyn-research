"""Test the public Osvyn split-manifest format without any network connection."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

FIELDS = ['site','recording_id','example_id','parent_recording_id','partition']


def audit(rows,hold_out_site=False):
    """Resolve renamed derivatives before counting independent evaluation units."""
    rows = list(rows)
    examples,parents,sites = set(),{},{}
    parts = set()
    for r in rows:
        if set(r)!=set(FIELDS) or any(not v or v!=v.strip() for v in r.values()):
            raise ValueError('Require all five manifest fields with no surrounding spaces')
        site,source,key,parent,split = (r[k] for k in FIELDS)
        if split not in ('train','validation','test'):
            raise ValueError('Unknown partition')
        if key in examples:
            raise ValueError('Repeated example ID')
        if parents.setdefault(source,parent)!=parent:
            raise ValueError('Ambiguous parent')
        for k in [source,parent]:
            if sites.setdefault(k,site)!=site:
                raise ValueError('One source appears at different sites')
        examples.add(key)
        parts.add(split)
    if not {'train','test'}<=parts:
        raise ValueError('Need both train and test examples')
    roots = {}
    def ancestor(k):
        path = set()
        while k not in roots and parents.get(k,k)!=k:
            if k in path:
                raise ValueError('Cyclic source lineage')
            path.add(k)
            k = parents[k]
        root = roots.get(k,k)
        for item in path:
            roots[item] = root
        return root
    groups,locations = defaultdict(set),defaultdict(set)
    for r in rows:
        groups[ancestor(r['recording_id'])].add(r['partition'])
        locations[r['site']].add(r['partition'])
    def counts(sets):
        return {a+'_'+b:sum(a in p and b in p for p in sets.values()) for a,b in
                [('train','validation'),('train','test'),('validation','test')]}
    crossed = counts(groups)
    exposed_sites = sum('test' in v and len(v)>1 for v in locations.values())
    return dict(examples=len(rows),roots=len(groups),shared=crossed,
                test_sites_seen=exposed_sites,require_new_site=hold_out_site,
                passed=not any(crossed.values()) and (not hold_out_site or not exposed_sites))


def kepler(cache,output):
    """A KIC star plays the role of the parent recording. Each TCE is an example."""
    import data
    with output.open('x',newline='') as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for part,name in [('train','train'),('val','validation'),('test','test')]:
            for k,i in data.read(cache,part,True):
                w.writerow(['Kepler',str(k),f'{k}-{i}',str(k),name])


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('manifest',type=Path)
    ap.add_argument('--hold-out-site',action='store_true')
    ap.add_argument('--export-kepler',type=Path,metavar='CACHE')
    args = ap.parse_args()
    if args.export_kepler:
        kepler(args.export_kepler,args.manifest)
    with args.manifest.open(encoding='utf-8-sig',newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames!=FIELDS:
            raise ValueError('Unexpected manifest fields')
        result = audit(reader,args.hold_out_site)
    print(json.dumps(result,indent=2))
    if not result['passed']:
        raise SystemExit(1)
