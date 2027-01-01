"""Paired times, completion, uncertainty and prefix stress on independent layout families."""
import json
from collections import Counter
from pathlib import Path
import math
from random import Random
import statistics
from archive import check,sha
import courses,trace
from benchmark import SEEDS
from census import interval,store
from suffix import reach


class Race:
    def __init__(self,line):
        self.line = line
        xs = list(map(float,line.split()))
        check(len(xs)==60 and all(map(math.isfinite,xs)))
        self.seed,self.layout,self.env,self.arm,self.steps,self.code,self.gates,self.active = map(int,xs[:8])
        self.end,self.score,self.six = xs[8:11]
        self.times = xs[11:18]
        self.cuts = [xs[i:i+7] for i in range(18,53,7)]
        self.actions = list(map(int,xs[53:]))
        self.ok = self.code==1
        check(self.ok==(self.gates==7) and self.code in range(1,6) and 0<=self.gates<=7)
        check(self.seed in SEEDS and self.arm in (0,1) and self.steps in (4,8))
        check(0<=self.env%10<3 and self.seed*100000+10*self.layout+self.env%10==self.env)
        check(self.score==(self.end if self.ok else 24.) and 0<=self.end<=24.0000001)
        check(self.active<=1200 and self.times[:self.gates]==sorted(set(self.times[:self.gates])))
        check(self.gates<6 and self.six==-1 or self.gates>=6 and self.times[5]==self.six)
        check(all(-1<=x<6 for x in self.actions))

    def prefix(self,index,gate):
        tick,*state = self.cuts[index]
        if tick<0:
            check(self.gates<6 or self.end<=self.six+.5*index+.02000001)
            return (self.score,)*3+(False,)
        t = tick*.02
        check(t<=self.end+1e-8 and self.six>0 and -.0000001<=t-self.six-.5*index<=.0200001)
        lo,hi = reach(t,state[:3],state[3:],gate)
        check(t<=lo<=self.score+1e-8 and self.score<=hi+1e-8,'bound violation')
        return t,lo,hi,True


def mean(xs):
    return sum(xs)/len(xs) if xs else None


def totals(block):
    return tuple(sum(x) for x in zip(*[(a.score,b.score,a.ok,b.ok,
        b.score-a.score if a.ok and b.ok else 0,int(a.ok and b.ok),1) for a,b in block]))


def estimate(x):
    a,b,i,j,delta,k,n = x
    return [(b/a-1)*100,(j-i)*100/n,delta/k if k else None]


def metrics(block):
    ea,eb,ec = estimate(totals(block))
    z = dict(paired_n=len(block),change_percent=ea,completion_points=eb,common_gap=ec,
             common=sum(a.ok and b.ok for a,b in block),lost=sum(a.ok and not b.ok for a,b in block),
             gained=sum(b.ok and not a.ok for a,b in block))
    for name,vals in zip(('tracker','learner'),zip(*block)):
        z[name] = dict(mean_score=mean([u.score for u in vals]),
                       success=sum(u.ok for u in vals),active=sum(u.active for u in vals),
                       mean_successful=mean([u.score for u in vals if u.ok]),
                       terminations=dict(Counter(str(u.code) for u in vals)))
    return z


def paired(pairs,layouts):
    rng = Random(325)
    by_family = {}
    for k in sorted(layouts):
        by_family.setdefault(layouts[k][0],[]).append(totals([(a,b) for a,b in pairs if a.layout==k]))
    check(len(by_family)==3 and all(len(v)==16 for v in by_family.values()))
    values = []
    for _ in range(5000):
        cells = [u for group in by_family.values() for u in rng.choices(group,k=len(group))]
        values.append(estimate(tuple(sum(t) for t in zip(*cells))))
    return [interval([x for x in v if x is not None]) for v in zip(*values)]


def direction(low,high):
    if low>0:return 1
    if high<0:return -1
    return 0


def estimate_prefix(rows):
    n = len(rows)
    actual,missing,forced,lower,upper = [],[],[],[],[]
    omitted = []
    wrong = [0,0]
    unpublished = [0,0]
    false = [0,0]
    for a,b,left,right in rows:
        t,x,y,p = left
        u,w,z,q = right
        for i,(pilot,v,m) in enumerate(((a,t,p),(b,u,q))):
            false[i] += int(m and not pilot.ok)
            unpublished[i] += int(m)
            wrong[i] += int(m and v!=pilot.score)
        actual.append(b.score-a.score)
        forced.append(u-t)
        lower.append((u-y,w-y))
        upper.append((z-t,z-x))
        if not p and not q:
            omitted.append(actual[-1])
        if p or q:
            missing.append((a,b))
    out = dict(n=n,unknown=unpublished,false_finishes=false,changed_scores=wrong,
               paired_omitted=len(missing),available_only=mean(omitted),
               ledger=mean(actual),as_finish=mean(forced))
    for name,i in [('clock',0),('kinematic',1)]:
        low,high = mean([v[i] for v in lower]),mean([v[i] for v in upper])
        check(low-1.e-8<=out['ledger']<=high+1.e-8)
        out[name] = [low,high,direction(low,high)]
    w0,w1 = [out[k][1]-out[k][0] for k in ('clock','kinematic')]
    out['narrowing'] = 1-w1/w0 if w0>1.e-10 else 0.
    out['imputed_reversal'] = bool(out['as_finish']*out['ledger']<0)
    out['omission_reversal'] = bool(out['available_only'] is not None and out['available_only']*out['ledger']<0)
    return out


def stress(pairs,layouts):
    result = {}
    for index in range(5):
        rows = [(a,b,a.prefix(index,layouts[a.layout][1][0]),b.prefix(index,layouts[b.layout][1][0]))
                for a,b in pairs]
        data = estimate_prefix(rows)
        blocks = [estimate_prefix([r for r in rows if r[0].layout==k]) for k in sorted(layouts)]
        data['layouts'] = dict(clock=sum(r['clock'][2]!=0 for r in blocks),
                               kinematic=sum(r['kinematic'][2]!=0 for r in blocks),
                               imputation_reversals=sum(r['imputed_reversal'] for r in blocks),
                               omission_reversals=sum(r['omission_reversal'] for r in blocks))
        for k,r in zip(sorted(layouts),blocks):
            if r['imputed_reversal']:
                data['first_reversal'] = dict(layout=k,imputed=r['as_finish'],actual=r['ledger'])
                break
        result[str(index*.5)] = data
    result['passes'] = result['0.5']['narrowing']>=.05
    return result


def evaluate(folder):
    tracks = {k:v for k,v in courses.read(folder/'courses.txt').items() if k>=300}
    runs = [Race(x) for x in (folder/'held.txt').read_text().splitlines()]
    index = {(r.env,r.arm,r.steps):r for r in runs}
    check(len(index)==len(runs)==1728)
    def collect(freq):
        return [(index[seed*100000+k*10+j,0,freq],index[seed*100000+k*10+j,1,freq])
                for seed in SEEDS for k in sorted(tracks) for j in range(3)]
    pairs = collect(4)
    fine = collect(8)
    result = dict(primary=metrics(pairs),fine=metrics(fine),intervals=paired(pairs,tracks),
                  by_seed={},by_family={},trace=[],digest=sha((folder/'held.txt').read_bytes()))
    for seed in SEEDS:
        result['by_seed'][str(seed)] = metrics([(a,b) for a,b in pairs if a.seed==seed])
    for family in ('eight','long','high'):
        result['by_family'][family] = metrics([(a,b)for a,b in pairs if tracks[a.layout][0]==family])
    r = result['primary']
    result['pass'] = (r['change_percent']<=-3 and result['intervals'][0][1]<0 and
                      r['completion_points']>=-2 and result['fine']['change_percent']<0 and
                      all(x['change_percent']<0 for x in result['by_seed'].values()) and
                      all(x['completion_points']>=-5 for x in result['by_family'].values()))
    games = [(x,y) for block,precise in zip(pairs,fine) for x,y in zip(block,precise)]
    common = [abs(a.end-b.end) for a,b in games if a.ok and b.ok]
    result['resolution'] = dict(flips=sum(a.ok!=b.ok for a,b in games),
                                mean_absolute=mean(common),max_absolute=max(common,default=None))
    worst = max(pairs,key=lambda p:p[1].score-p[0].score)
    result['worst'] = dict(seed=worst[0].seed,layout=worst[0].layout,repeat=worst[0].env%10,
                           loss=worst[1].score-worst[0].score)
    result['stress'] = stress(pairs,tracks)
    for env in dict.fromkeys([25103000,67704001,82305002,worst[0].env]):
        for arm in (0,1):
            item = index[env,arm,4]
            result['trace'].append(trace.replay(folder/'simulate',folder,item.seed,arm,item.layout,env%10,4,item.line))
    store(folder/'scores.json',result)
    print('Scored 432 held-out pairs at both resolutions and all five truncation horizons',flush=True)
