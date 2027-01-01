"""Keep related records together, preserving three exact split sizes with minimum reassignment."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from related import components


def families(partition, links):
    n = len(partition)
    if not 3<=n<=2000 or any(type(x)!=int for x in partition) or set(partition)!={0,1,2}:
        raise ValueError("expected 3 to 2000 assignments with three nonempty partitions")
    for edge in links:
        if len(edge)!=2 or any(type(i)!=int or not 0<=i<n for i in edge):
            raise ValueError("invalid link")
    return components(n,links)


def repair(partition, links):
    blocks = families(partition,links)
    capacity = [partition.count(j) for j in range(3)]
    costs = [(len(block),[sum(partition[i]!=j for i in block) for j in range(3)]) for block in blocks]
    shape = (capacity[0]+1,capacity[1]+1)
    if shape[0]*shape[1]*(len(blocks)+16)>160_000_000:
        raise ValueError("state space too large for this small exact solver")
    sentinel = 30000
    best = np.full(shape,sentinel,dtype=np.int16)
    best[0,0] = 0
    choices = []
    for size,fee in costs:
        new = np.full_like(best,sentinel)
        action = np.full(shape,-1,dtype=np.int8)
        for arm,(dx,dy) in enumerate(((size,0),(0,size),(0,0))):
            if dx>=shape[0] or dy>=shape[1]:
                continue
            candidate = best[:shape[0]-dx,:shape[1]-dy]+fee[arm]
            old = new[dx:,dy:]
            win = candidate<old
            old[win] = candidate[win]
            action[dx:,dy:][win] = arm
        choices.append(action)
        best = new
    if best[-1,-1]==sentinel:
        raise ValueError("these families cannot fill the requested counts")
    pos = capacity[:2]
    assigned = [-1]*len(partition)
    for block,action in reversed(list(zip(blocks,choices))):
        arm = int(action[tuple(pos)])
        if arm<0:
            raise RuntimeError("unreachable state")
        if arm<2:
            pos[arm] -= len(block)
        for i in block:
            assigned[i] = arm
    moved = sum(u!=v for u,v in zip(partition,assigned))
    if pos!=[0,0] or Counter(assigned)!=Counter(partition) or any(assigned[i]!=assigned[j] for i,j in links):
        raise RuntimeError("invalid repair")
    if moved!=best[-1,-1]:
        raise RuntimeError("incorrect cost")
    return dict(assigned=assigned,moved=moved,bound=sum(min(f) for _,f in costs),
                families=len(blocks),sizes=capacity)


def verify(partition,edges,answer):
    """Independent graph traversal and lower bound. Fall back to reverse min-plus DP."""
    graph = {i:set() for i in range(len(partition))}
    for u,v in edges:
        graph[u].add(v)
        graph[v].add(u)
    blocks = []
    seen = set()
    for start in graph:
        if start in seen:
            continue
        todo = [start]
        group = set()
        while todo:
            v = todo.pop()
            if v in group:
                continue
            group.add(v)
            todo.extend(graph[v]-group)
        seen.update(group)
        blocks.append(group)
    after = answer["assigned"]
    changes = sum(1 for i,g in enumerate(partition) if after[i]!=g)
    if (Counter(after)!=Counter(partition) or changes!=answer["moved"] or
            any(len({after[i] for i in b})!=1 for b in blocks)):
        raise ValueError("invalid assignment or cost")
    counts = [Counter(partition[i] for i in b) for b in blocks]
    lower = sum(len(b)-max(c.values()) for b,c in zip(blocks,counts))
    if lower!=answer["bound"] or len(blocks)!=answer["families"]:
        raise ValueError("incorrect lower bound")
    if lower==changes:
        return "component bound"
    # Maximize unchanged positions, using the two smallest bins as explicit coordinates.
    sizes = Counter(partition)
    u,v,w = sorted(sizes,key=sizes.get)
    gain = np.full((sizes[u]+1,sizes[v]+1),-10000,dtype=int)
    gain[0,0] = 0
    for c in reversed(counts):
        z = sum(c.values())
        current = gain+c[w]
        current[z:] = np.maximum(current[z:],gain[:-z]+c[u])
        current[:,z:] = np.maximum(current[:,z:],gain[:,:-z]+c[v])
        gain = current
    if gain[-1,-1]!=len(after)-changes:
        raise ValueError("not optimal")
    return "reverse retention maximum"


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path,help="JSON with partition and links, numeric positions only")
    d = json.loads(p.parse_args().input.read_text())
    result = repair(d["partition"],d["links"])
    result["verified_by"] = verify(d["partition"],d["links"],result)
    print(json.dumps(result,indent=2))
