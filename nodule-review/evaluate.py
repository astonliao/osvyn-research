"""One frozen test comparison and separate bookkeeping sensitivity analyses."""
from pathlib import Path
import json
import sys
import numpy as np
from intake import check,sha
from inputs import load
from learner import predict,ARMS,SEEDS
from export import confirm
from scans import save
import froc


def encoding(data,pred,reference,uncertainty):
    report = {}
    for arm,values in pred.items():
        rows = {}
        for digits in (3,2,1,0):
            scores = {}
            for mode in ('strict','before','none'):
                x = froc.score(data,values,digits,mode)
                scores[mode] = froc.report(x,False)
                if mode=='strict' and digits==2:
                    scores['difference'] = froc.contrast(x,reference[arm])
                    scores['paired'] = froc.bounds(uncertainty[arm+'.2']-uncertainty[arm])
            rows[str(digits)] = scores
        rows['unlimited'] = froc.report(froc.score(data,values,None,'none'),False)
        rows['alternative_diameter'] = froc.report(froc.score(data,values,None,'strict',1.),False)
        rows['order'] = confirm(data,values)
        report[arm] = rows
    return report


def compare(a,b,seed_reports,curves,samples):
    one = froc.contrast(curves[a],curves[b])
    diff = one['change']
    bounds = froc.bounds(samples[a]-samples[b])
    info = [froc.report(curves[arm]) for arm in (a,b)]
    g1,g2 = (v['groups'] for v in info)
    group_diff = {k:g1[k]['sensitivity']-g2[k]['sensitivity'] for k in g1}
    check(set(group_diff)>={'subset2','subset3','under6','middle','10plus'})
    worst = min(group_diff,key=group_diff.get)
    individual = [x['sensitivities'][3]-y['sensitivities'][3]
                  for x,y in zip(seed_reports[a],seed_reports[b])]
    gates = dict(sensitivity=diff[3]>=.03,uncertainty=bounds[3][0]>0,
                 average=sum(diff)>0,no_regression=min(diff)>=-.02,
                 group=group_diff[worst]>=-.05,repeat=sum(d>0 for d in individual)>=2)
    return dict(one,comparator=b,average_change=sum(diff)/7,intervals=bounds,
                criteria=gates,passed=all(gates.values()),seed_differences=individual,
                subgroup=group_diff,worst=worst)


def held(cache,blocks,folder):
    lock = json.loads((folder/'train.json').read_text())
    dev = json.loads((folder/'development.json').read_text())
    check(dev['models']==sha((folder/'train.json').read_bytes()))
    data = load(cache,blocks,'held')
    baseline = dev['baseline']
    check(baseline in ('axial','multiview'))
    main,probs,individual,errors,digests = {},{},{},{},{}
    for arm in ARMS:
        pred,err = predict(folder,data,arm,lock['arms'])
        raw = pred[:,:,dev['choices'][arm]]
        individual[arm] = [froc.report(froc.score(data,row),False) for row in raw]
        probs[arm] = raw.mean(axis=0)
        errors[arm],digests[arm] = err,sha(raw.tobytes())
        main[arm] = froc.score(data,probs[arm])
    print('Verified forests, raw thresholds and blinded groups on',len(data),'scans',flush=True)
    more = {arm+'.2':froc.score(data,v,2) for arm,v in probs.items()}
    intervals = froc.bootstrap({**main,**more})
    results = {arm:dict(froc.report(samples),intervals=froc.bounds(intervals[arm]))
               for arm,samples in main.items()}
    evaluation = {arm:compare('sphere',arm,individual,main,intervals)
                  for arm in ('axial','multiview')}
    save(folder/'test.json',dict(rates=froc.RATES.tolist(),comparisons=evaluation,
        baseline=baseline,passed=evaluation[baseline]['passed'],arms=results,individual=individual,
        errors=errors,digests=digests,method_hash=sha((folder/'development.json').read_bytes())))
    print('Paired patient draws 5000, primary decision',evaluation[baseline]['passed'],flush=True)
    exporting = encoding(data,probs,main,intervals)
    old = evaluation[baseline]['change'][3]
    new = froc.contrast(more['sphere.2'],more[baseline+'.2'])['change'][3]
    changes = exporting[baseline]['2']['difference']['change']
    effect = max(map(abs,changes))
    save(folder/'encoding.json',dict(arms=exporting,baseline=baseline,old=old,new=new,
        reversal=old*new<0,largest_change=effect,material=effect>=.03 or old*new<0))
    print('Replayed four precisions and all rank, prefix, binary16 and binary32 conversions',flush=True)


if __name__=='__main__':
    held(*map(Path,sys.argv[1:]))
