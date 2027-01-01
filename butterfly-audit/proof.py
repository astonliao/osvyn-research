"""Prove a fixed source review set across all completions of a partial matching."""
from functools import lru_cache
from pathlib import Path
import argparse
import json
import math


def require(ok):
    if not ok:
        raise ValueError('invalid, ambiguous or inconsistent audit')


def pair(edge):
    require(isinstance(edge,(list,tuple)) and len(edge)==2)
    require(all(type(v)==str and len(v)>1 and v[0] in 'AB' for v in edge))
    require(edge[0][0]!=edge[1][0])
    return tuple(sorted(edge))


def facts(yes,no):
    positive = set(map(pair,yes))
    negative = set(map(pair,no))
    require(len(positive)==len(yes) and len(negative)==len(no))
    endpoints = {v:p for p in positive for v in p}
    require(len(endpoints)==2*len(positive) and not positive & negative)
    return positive,negative,endpoints


def ratio(a,b):
    return a/b if b else 1.


def alternatives(trials):
    """Each possible yes lowers or leaves the ranking key. No context IDs enter the score."""
    result = {}
    for r in trials:
        key,ids,d = r['tie'],r['files'],r['d']
        require(type(key)==str and key and key not in result)
        require(type(ids)==list and len(ids)==len(set(ids))==3)
        require(all(type(v)==str and len(v)>1 and v[0] in 'AB' for v in ids))
        require(type(d)==list and len(d)==3 and all(type(x) in (float,int) and
                math.isfinite(x) and x>=0 for x in d) and d==sorted(d))
        edge = pair(ids[:2]) if ids[0][0]!=ids[1][0] else None
        hi = (ratio(d[0],d[1]),key)
        lo = (ratio(d[0],d[2]),key) if edge else hi
        result[key] = (edge,lo,hi)
    return result


def cover(graph):
    """Exact minimum vertex cover of remaining false-pair constraints."""
    @lru_cache(None)
    def solve(edges):
        if not edges:
            return ()
        u,v = edges[0]
        def take(x):
            return (x,)+solve(tuple(e for e in edges if x not in e))
        return min(map(take,(u,v)),key=lambda z:(len(z),z))
    return set(solve(tuple(sorted(graph))))


def compress(must, forbid, endpoints):
    yes,no = set(must),set()
    graph = set()
    for e in sorted(forbid):
        candidates = {endpoints[v] for v in e if v in endpoints}
        if not candidates:
            no.add(e)
        elif len(candidates)==1:
            yes.update(candidates)
        else:
            graph.add(tuple(sorted(candidates)))
    yes.update(cover({p for p in graph if not yes.intersection(p)}))
    return sorted(yes),sorted(no)


def solve(trials,links,budget):
    """Custodian side. Links are the complete disjoint matching known to the custodian."""
    pos,_,ends = facts(links,[])
    options = alternatives(trials)
    require(type(budget)==int and 0<budget<len(options))
    ranked = sorted(lo if e in pos else hi for e,lo,hi in options.values())
    selected = sorted(k for _,k in ranked[:budget])
    last,first = ranked[budget-1:budget+1]
    cuts = {last}
    for _,lo,hi in options.values():
        cuts.update(score for score in (lo,hi) if last<=score<first)
    def plan(cut):
        critical = {e for e,lo,hi in options.values() if lo<=cut<hi}
        yes,no = compress(critical & pos,critical-pos,ends)
        return len(yes)+len(no),len(critical),cut,yes,no
    cost,critical,cut,yes,no = min(map(plan,sorted(cuts)))
    certificate = dict(selected=selected,cut=list(cut),yes=yes,no=no)
    summary = dict(disclosed=cost,critical_at_best_cut=critical,candidate_cuts=len(cuts),
                   distinct_pairs=len({e for e,_,_ in options.values() if e}),
                   complete_positives=len(pos),positive=len(yes),negative=len(no))
    return certificate,summary


def verify(trials,budget,proof):
    """Auditor side. The scope, triples, tie keys, and yes/no statements must be trusted."""
    pos,neg,ends = facts(proof['yes'],proof['no'])
    options = alternatives(trials)
    require(type(budget)==int and 0<budget<len(options))
    cut = tuple(proof['cut'])
    require(len(cut)==2 and type(cut[0]) in (int,float) and
            math.isfinite(cut[0]) and type(cut[1])==str)
    chosen = set(proof['selected'])
    require(budget==len(chosen)==len(proof['selected']) and chosen<=options.keys())
    for key,(e,lo,hi) in options.items():
        # A proposed yes is possible unless explicitly barred or one endpoint is taken.
        linked = e in pos
        free = bool(e) and e not in neg and all(x not in ends for x in e)
        if key in chosen:
            require((lo if linked else hi)<=cut)
        else:
            require((lo if linked or free else hi)>cut)
    return True


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode',choices=['prove','verify'])
    p.add_argument('requests',type=Path)
    p.add_argument('relationships_or_proof',type=Path)
    args = p.parse_args()
    data = json.loads(args.requests.read_text())
    item = json.loads(args.relationships_or_proof.read_text())
    if args.mode=='prove':
        proof,_ = solve(data['rows'],item,data['budget'])
        print(json.dumps(proof,sort_keys=True))
    else:
        verify(data['rows'],data['budget'],item)
        print('Verified every decision under all permitted matchings')
