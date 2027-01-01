"""Independent implementations of lesion assignment and mark selection."""
from collections import Counter
import math
import numpy as np
from intake import check


def within(xyz,refs,sentinel=10.):
    check(len(xyz.shape)==2 and xyz.shape[1]==3 and refs.shape[1]==4)
    if len(refs)==0:
        return np.empty((len(xyz),0),dtype=bool)
    squared = np.zeros((len(xyz),len(refs)))
    for k in range(3):
        squared += (xyz[:,k,None]-refs[None,:,k])**2
    radius = np.where(refs[:,3]==-1,sentinel,refs[:,3])/2.
    return squared<radius[None,:]**2


def classify(xyz,reference,sentinel=10.):
    positive,other = reference
    match = within(xyz,positive)
    false = ~match.any(axis=1)
    false[false] = ~within(xyz[false],other,sentinel).any(axis=1)
    return match,false


def cap_mask(scores,limit=100):
    check(scores.ndim==1 and np.isfinite(scores).all() and limit>0)
    if len(scores)<=limit:
        return np.ones(len(scores),dtype=bool)
    threshold = np.partition(scores,len(scores)-limit-1)[len(scores)-limit-1]
    return scores>threshold


def score_groups(scores,match,fp,keep):
    check(len(scores)==len(match)==len(keep)==len(fp))
    best = np.full(match.shape[1],-np.inf)
    for j,col in enumerate(match.T):
        entries = scores[keep & col]
        if len(entries):
            best[j] = entries.max()
    return best,scores[keep & fp]


def audit_scan(rows,reference):
    scores = rows[:,3]
    match,fp = classify(rows[:,:3],reference)
    mask = cap_mask(scores)
    strict,strict_fp = score_groups(scores,match,fp,mask)
    ordinary,ordinary_fp = score_groups(scores,match,fp,np.ones(len(rows),bool))
    _,alternate = classify(rows[:,:3],reference,1.)
    matches = match.any(axis=1)
    return dict(available=len(rows),references=len(ordinary),detected=int(np.isfinite(ordinary).sum()),
                capped_detections=int(np.isfinite(strict).sum()),eligible=int(mask.sum()),
                false=len(ordinary_fp),capped_false=len(strict_fp),alternate_false=int(alternate.sum()),
                multi_reference=int((match.sum(axis=1)>1).sum()),positive_centers=int(matches.sum()),
                ignored=int((~matches&~fp).sum()),capped_alternate_false=int((alternate&mask).sum()))


def verify_sample(rows,refs):
    """Python scalar distances and an independently sorted cutoff on the original sample."""
    positive,negative = refs
    labels = positive.tolist()
    extras = negative.tolist()
    marks = rows.tolist()
    threshold = -math.inf if len(marks)<=100 else sorted((v for *_,v in marks),reverse=True)[100]
    best = [None]*len(labels)
    false = capped = 0
    for x,y,z,v in marks:
        found = False
        for j,(cx,cy,cz,d) in enumerate(labels):
            if math.dist((x,y,z),(cx,cy,cz))<d/2:
                found = True
                if best[j] is None or v>best[j]:
                    best[j]=v
        if found:
            continue
        for cx,cy,cz,d in extras:
            r = 5. if d<0 else d/2
            if abs(z-cz)<r and math.hypot(x-cx,y-cy,z-cz)<r:
                break
        else:
            false += 1
            capped += int(v>threshold)
    return false,capped,sum(b is not None for b in best),sum(b is not None and b>threshold for b in best)


def demo(cache,out):
    import inputs,zipfile
    ref = inputs.references(cache)
    people = inputs.subjects(cache,ref)
    report = dict(scans=len(ref),people=len(set(people.values())))
    with zipfile.ZipFile(cache/inputs.EVAL) as z:
        path = 'evaluationScript/'
        text = z.read(path+'noduleCADEvaluationLUNA16.py')
        check(b'maxNumberOfCADMarks=100' in text and b'diameter = 10.0' in text)
        check(b'548420' in z.read(path+'exampleFiles/evaluation/CADAnalysis.txt'))
    for name,original in [('illustration',True),('v2',False)]:
        table = inputs.candidates(cache,ref,original)
        check(set(table)==set(ref))
        summary = Counter()
        for k,rows in table.items():
            if original:
                outcome = audit_scan(rows,ref[k])
                check(verify_sample(rows,ref[k])==tuple(outcome[x] for x in (
                    'false','capped_false','detected','capped_detections')),'independent matching failure')
            else:
                # Evaluate geometric availability only, never treat class annotations as predictions.
                match,fp = classify(rows[:,:3],ref[k])
                outcome = dict(available=len(rows),references=match.shape[1],
                               detected=int(match.any(axis=0).sum()),positive_centers=int(match.any(axis=1).sum()),
                               labeled=int(rows[:,3].sum()),label_discrepancies=int((rows[:,3]!=match.any(axis=1)).sum()),
                               multi_reference=int((match.sum(axis=1)>1).sum()))
            summary.update(outcome)
        del table
        print(name,dict(summary),flush=True)
        report[name] = dict(summary)
    inputs.save(out,report)


if __name__=='__main__':
    from pathlib import Path
    import sys
    demo(Path(sys.argv[1]),Path(sys.argv[2]))
