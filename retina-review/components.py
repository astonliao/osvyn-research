"""Post hoc geometry check. Reference substitutions are diagnostics, not predictions or treatments."""
import json
from pathlib import Path
import sys
import numpy as np
import measure
import pipeline
import review
import segment


def height(m):
    r = np.nonzero(m)[0]
    if r.size==0:
        raise ValueError('Diagnostic assumes nonempty components')
    return int(max(r))-int(min(r))+1


def overlap(a,b):
    inter = int(np.count_nonzero(np.logical_and(a,b)))
    union = int(np.count_nonzero(np.logical_or(a,b)))
    return (2*inter)/(union+inter) if union else 1.


def attribution(m,refs):
    d,c = map(height,m)
    ratios = []
    estimated = []
    for ref in refs:
        disc,cup = map(height,ref)
        truth = cup/disc
        ratios.append(truth)
        # Change one height at a time. Keep the other fixed at its prediction.
        estimated.append([min(1.,abs(h-truth)) for h in (c/d,cup/d,c/disc)])
    return [*np.mean(estimated,axis=0),abs(ratios[0]-ratios[1])/2,
            *[np.mean([overlap(m[j],ref[j]) for ref in refs]) for j in range(2)]]


def diagnose(cache,folder):
    pipeline.verify_cache(cache)
    pipeline.require(pipeline.lock(folder)==pipeline.read(folder/'locked.json'),'Changed inputs')
    segment.setup()
    reference = pipeline.read(folder/'test.json')['mask_review']
    cut = pipeline.read(folder/'development.json')['cut']
    eyes = measure.ids(cache,'test')
    nets = [segment.load(folder/f'seed{s}.npz') for s in segment.SEEDS]
    rows,signals = [],[]
    for i in range(0,len(eyes),4):
        block = eyes[i:i+4]
        images = np.stack([segment.original(cache,k) for k in block])
        maps = [segment.predict(net,images) for net in nets]
        for k,a,b in zip(block,*maps):
            masks,signal = review.infer((a,b),cut)
            signals.append([signal[key] for key in review.SIGNALS])
            rows.append(attribution(masks['constrained'],measure.references(cache,k)))
    n = len(rows)//2
    tie = np.random.default_rng(827).permutation(n)
    ranks = review.priorities(np.asarray(signals))['combined']
    selected = review.ordering(ranks,tie)[:n//4]
    requested = np.repeat(np.isin(np.arange(n),selected),2)
    errors,cup,disc,lower,dice,_ = np.array(rows).T
    flagged = errors>=.10
    missed = flagged & ~requested
    pipeline.require(flagged.sum()==reference['flagged'],'Label count')
    pipeline.require(missed.sum()==reference['queue']['combined']['missed'],'Queue reconstruction')
    pipeline.require(abs(errors[missed].max()-reference['failure']['worst_unreviewed_error'])<1e-12,
                     'Worst unreviewed case')
    pipeline.require(abs(errors.mean()-reference['performance']['constrained']['mean_ratio_error'][0])<1e-12,
                     'Mean ratio error')
    def counts(t):
        return dict(eyes=int(t.sum()),high_disc=int((dice[t]>=.9).sum()),
                    unavoidable_from_disagreement=int((lower[t]>=.10).sum()),
                    below_flag_if_reference_cup_height=int((cup[t]<.10).sum()),
                    below_flag_if_reference_disc_height=int((disc[t]<.10).sum()),
                    neither_substitution_sufficient=int(((cup[t]>=.10)&(disc[t]>=.10)).sum()))
    return dict(flagged=counts(flagged),unreviewed=counts(missed))


if __name__=='__main__':
    result = diagnose(*map(Path,sys.argv[1:]))
    print(json.dumps(result,indent=2,sort_keys=True))
