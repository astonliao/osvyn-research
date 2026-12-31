"""Independent scalar verification of mask and queue results, conditional on per-eye measurements."""
from collections import Counter
from statistics import mean
import math
import numpy as np


def require(ok,msg):
    if not ok:
        raise ValueError('Independent audit failed for '+msg)


def midrank(seq):
    count = Counter(seq)
    seen = 0
    ranks = {}
    for key in sorted(count):
        ranks[key] = (seen+.5*count[key])/len(seq)
        seen += count[key]
    return [ranks[x] for x in seq]


def check_queue(scores,counts,tie,subset):
    n = len(subset)
    signals = {label:[scores[i][k] for i in subset]
               for k,label in enumerate(['uncertainty','disagreement','spread'])}
    signals['combined'] = [sum(r)/3 for r in zip(*(midrank(a) for a in signals.values()))]
    result = {}
    for name,array in signals.items():
        order = sorted(range(n),key=lambda j:(-array[j],tie[subset[j]]))
        result[name] = sum(counts[subset[j]] for j in order[:n//4])
    result['uniform'] = sum(counts[j] for j in subset)*(n//4)/n
    return result


def verify(report,rows,signals,development):
    n = len(rows['constrained'])//2
    require(n==(47 if development else 51),'support')
    require(signals.shape==(2*n,3) and np.isfinite(signals).all(),'score geometry')
    require(len(rows)==6,'baselines')
    averages = {}
    for name,values in rows.items():
        require(len(values)==2*n,'missing measurements')
        dice = [v for row in values for grader in row['dice'] for v in grader]
        mae = [v for row in values for v in row['ratio_error']]
        require(len(dice)==8*n and len(mae)==4*n and all(0<=v<=1 for v in dice+mae),'range')
        result = report['performance'][name]
        averages[name] = mean(dice)
        require(abs(mean(dice)-result['mean_dice'][0])<1e-12,'mean Dice')
        require(abs(mean(mae)-result['mean_ratio_error'][0])<1e-12,'mean ratio error')
        for j in range(2):
            for k in range(2):
                average = mean(row['dice'][j][k] for row in values)
                require(abs(average-result['by_grader_and_structure'][j][k])<1e-12,'grader or structure')
    for k,v in averages.items():
        diff = averages['constrained']-v
        require(abs(diff-report['performance'][k]['paired_dice_gain'][0])<1e-12,'paired Dice')
    truth = [sum(row['ratio_error'])>=.2 for row in rows['constrained']]
    counts = [int(a)+int(b) for a,b in zip(truth[::2],truth[1::2])]
    scores = [[max(a,b) for a,b in zip(*pair)] for pair in zip(signals[::2].tolist(),signals[1::2].tolist())]
    require(sum(counts)==report['flagged'] and n//4==report['budget_people'],'review support')
    rng = np.random.default_rng(827)
    tie = rng.permutation(n).tolist()
    actual = check_queue(scores,counts,tie,list(range(n)))
    require(actual=={k:v['caught'] for k,v in report['queue'].items()},'selected counts')
    if development:
        best = min((k for k in actual if k!='combined'),key=lambda k:(-actual[k],k))
        require(best==report['baseline'],'development control')
    samples = []
    for _ in range(2000):
        draw = rng.choice(n,size=n).tolist()
        total = sum(counts[i] for i in draw)
        if total:
            scored = check_queue(scores,counts,tie,draw)
            samples.append((scored['combined']-scored[report['baseline']])/total)
    require(2000-len(samples)==report['zero_flag_draws'],'empty draws')
    gain,lo,hi = report['queue'][report['baseline']]['combined_gain']
    if samples:
        low,high = np.percentile(samples,[2.5,97.5])
        require(abs(lo-low)<1e-12 and abs(hi-high)<1e-12,'paired queue interval')
        require(report['gates']['queue']==(gain>=.10 and low>0),'queue gate')
    else:
        require(gain is None and not report['gates']['queue'],'unsupported comparison')
    print('Scalar replay agrees across six mask methods, all five queues and 2000 bootstrap draws',n,flush=True)
