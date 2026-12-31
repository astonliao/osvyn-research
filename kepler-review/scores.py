"""Compact independent replay from model outputs and the publisher's original labels."""
import argparse
import base64
import csv
import json
import math
from pathlib import Path
import numpy as np

import audit
import check_split
import data
import lineage
import report
import route


def require(ok,field):
    if not ok:
        raise ValueError('Mismatch: '+field)


def pack(fit):
    # The networks emit float32. Encode only their own outputs, in file order.
    result = {}
    for k in ['validation','test','exposed']:
        with np.load(fit/(k+'.npz'),allow_pickle=False) as z:
            scores = z['p']
            raw = scores.astype('<f4')
            np.testing.assert_array_equal(scores,raw.astype(float))
            result[k] = base64.b64encode(raw.tobytes()).decode('ascii')
    return result


def unpack(d,k,n):
    raw = base64.b64decode(d[k],validate=True)
    p = np.frombuffer(raw,dtype='<f4').reshape(3,n).astype(float)
    require(np.all((0<=p)&(p<=1)),k+' probability range')
    return p


def check_event(y,p,r):
    pos,neg = p[y],p[~y]
    above = sum(np.sum(v>neg) for v in pos)
    ties = sum(np.sum(v==neg) for v in pos)
    auc = (above+.5*ties)/(len(pos)*len(neg))
    ap = np.mean([np.sum(pos>=v)/np.sum(p>=v) for v in pos])
    for k,m in dict(auc=auc,ap=ap,accuracy=np.mean((p>=.5)==y),brier=np.mean((p-y)**2)).items():
        require(abs(m-r[k])<1e-12,k)


def verify(folder,cache):
    expected = json.loads((data.ROOT/'reference.json').read_text())
    outputs = json.loads((data.ROOT/'outputs.json').read_text())
    fit = folder/'fit'
    fit.mkdir(parents=True)
    cache.mkdir(parents=True,exist_ok=True)
    ids = {k:list(data.read(cache,k,True)) for k in ('train','val','test')}
    require(check_split.inspect(ids)==expected['inventory'],'archive split')
    orig = {k:{x for x,i in v} for k,v in ids.items()}
    blocked = {'train':orig['test']|orig['val'],'val':orig['test'],'test':set()}
    group_sets = {}
    rows = {}
    for split in ('train','val','test'):
        target = dict(train='train',val='validation',test='test')[split]
        ref = expected[target] if split!='test' else expected['evaluation']['test']
        keep = [(k,data.LABELS.index(tag)) for k,tag,g,l,period in data.read(cache,split)
                if k[0] not in blocked[split] and tag!='UNK']
        keys = np.array([k for k,_ in keep])
        y = np.array([tag for _,tag in keep])
        hosts = set(keys[:,0])
        require(len(keep)==ref['n'] and len(hosts)==ref['stars'],target+' counts')
        require(all(not hosts.intersection(v) for v in group_sets.values()),'overlapping stars')
        require(all(sum(y==i)==ref['labels'][label] for i,label in enumerate(data.LABELS)),'label counts')
        group_sets[split] = hosts
        if split=='train':
            continue
        p = unpack(outputs,target,len(y))
        np.savez(fit/(target+'.npz'),ids=keys,labels=y,p=p)
        rows[split] = keys,y,p
    def grouped(k):
        keys,y,p = rows[k]
        return route.group((str(star),str(i),float(q),int(tag==2))
                           for (star,i),tag,q in zip(keys,y,p.mean(0)))
    calibration = route.calibrate(grouped('val'))
    require(calibration['policies']==expected['calibration']['policies'],'thresholds')
    for a,b in zip(calibration['tests'],expected['calibration']['tests']):
        require(all(abs(a[k]-b[k])<1e-10 for k in ('p','n','errors','holm','bonferroni')),'risk tests')
    results = expected['evaluation']
    keys,tags,p = rows['test']
    average = p.mean(0)
    for name,s in zip(('19','47','83','ensemble'),[*p,average]):
        check_event(tags==2,s,results['events'][name])
    groups = grouped('test')
    for name,cut in calibration['policies'].items():
        auto = [g for g in groups if route.accept(g,cut)]
        ref = results['policies'][name]['automatic']
        counts = len(auto),sum(g.wrong for g in auto),sum(g.fp for g in auto),sum(g.fn for g in auto)
        require(counts==tuple(ref[k] for k in ['n','wrong','false_promotions','missed_candidates']),name)
        print(name,'automatic / wrong / FP / FN',*counts)
    valkeys,valtags,valp = rows['val']
    select = np.isin(valkeys[:,0],list(orig['train']))
    exposed = unpack(outputs,'exposed',int(sum(select)))
    host,idx = np.unique(valkeys[select,0],return_inverse=True)
    for k,s in [('clean',valp[:,select]),('exposed',exposed)]:
        diff = expected['diagnostic']['results']['ensemble']
        y = valtags[select]==2
        score = s.mean(0)
        for field,v in [('accuracy',(score>=.5)==y),('brier',(score-y)**2)]:
            actual = (np.bincount(idx,weights=v)/np.bincount(idx)).mean()
            require(abs(actual-diff[field][k])<1e-12,k+' '+field)
    lookup = {g.key:g for g in groups}
    with (folder/'queue.csv').open('x',newline='') as f:
        w = csv.writer(f)
        w.writerow(['kepid','tce_plnt_num','probability','decision','star_confidence',
                    'action','ensemble_range','review_rule','pooled_rule'])
        for (k,i),q,spread in zip(keys,average,np.ptp(p,axis=0)):
            g = lookup[str(k)]
            modes = ['auto' if route.accept(g,calibration['policies'][a]) else 'review'
                     for a in ('holm','empirical')]
            w.writerow([int(k),int(i),float(q),'PC' if q>=.5 else 'other',g.confidence,
                        g.action,float(spread),*modes])
    for filename,contents in [('training',dict(archived=expected['inventory'])),
                              ('results',results),('diagnostic',expected['diagnostic'])]:
        (fit/(filename+'.json')).write_text(json.dumps(contents))
    # Viewer and audit use the conventional folder layout.
    if cache.resolve()==(folder/'curves').resolve():
        report.render(folder)
        audit.replay(folder)
    print('Verified reference scores. This command does not train models.')


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--directory',type=Path,default=Path('scores'))
    ap.add_argument('--cache',type=Path,help='Existing shards. External cache skips the viewer and CSV cross-check.')
    opts = ap.parse_args()
    opts.directory.mkdir(parents=True,exist_ok=False)
    verify(opts.directory,opts.cache or opts.directory/'curves')
