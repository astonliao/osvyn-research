"""Run the frozen comparison or provide a development profile file."""
import sys, pathlib, json, random
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from repair import repair
from stats import interval
from statistics import mean

METHODS = ['fresh','majority','greedy','exact']


def trial(profile, seed):
    hosts = [key for key,count in profile.items() for _ in range(count)]
    random.Random(301 + seed).shuffle(hosts)
    data = [(i+1, int(label)) for i,group in enumerate(hosts) for label in group]
    order = list(range(len(data)))
    random.Random(seed).shuffle(order)
    goal = len(order)//5
    test = set(order[:goal])
    rows = [(k, j in test) for j,(k,_) in enumerate(data)]
    before = sum(data[j][1] for j in test)
    crossing = len({k for k,t in rows if t} & {k for k,t in rows if not t})
    counts,drift = {},{}
    for method in METHODS:
        flags = repair(rows, method, seed)
        groups = {k for (k,_),v in zip(rows, flags) if v}
        if len(flags)!=len(data) or sum(flags)!=goal or any((k in groups)!=v for (k,_),v in zip(rows,flags)):
            raise AssertionError('constraint violated')
        counts[method] = sum(f!=v for f,(_,v) in zip(flags,rows))
        drift[method] = abs(sum(label for (_,label),v in zip(data,flags) if v)-before)/goal
    counts['best_heuristic'] = min(counts['majority'],counts['greedy'])
    return counts,drift,crossing


def evaluate(blocks):
    runs = [[trial(p,s) for s in [11,22,33,44,55]] for p in blocks]
    all_runs = sum(runs,[])
    total = {m:sum(c[m] for c,d,n in all_runs) for m in METHODS+['best_heuristic']}
    paired = {m:interval([mean(c[m]-c['exact'] for c,d,n in block) for block in runs])
              for m in ['fresh','majority','greedy','best_heuristic']}
    drift = {m:round(mean(d[m] for c,d,n in all_runs),6) for m in METHODS}
    return dict(rows=sum(len(k)*v for p in blocks for k,v in p.items()),
                hosts=sum(sum(p.values()) for p in blocks),blocks=len(blocks),cases=len(all_runs),
                cases_with_overlap=sum(n>0 for c,d,n in all_runs),moves=total,
                cases_beating_best=sum(c['exact']<c['best_heuristic'] for c,d,n in all_runs),
                cases_losing_to_best=sum(c['exact']>c['best_heuristic'] for c,d,n in all_runs),
                mean_saved_and_95pct_interval=paired,mean_abs_fraction_change=drift,
                max_exact_fraction_change=round(max(d['exact'] for c,d,n in all_runs),6),
                relative_reduction=round(1-total['exact']/total['fresh'],6))


if __name__=='__main__':
    path = pathlib.Path(sys.argv[1]) if len(sys.argv)>1 else pathlib.Path(__file__).with_name('profiles.json')
    print(json.dumps(evaluate(json.loads(path.read_text())),indent=2,sort_keys=True))
