"""Evaluate locked models. The run directory retains all image arrays and lookup triples."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

import diffusion as model
import measure as m
from source import check, sha


def questions(values,requests,attempts,keep,origin,world,mode):
    return [dict(tie=q['tie'],root=a['origin'],edit=i//2,scope=a['present'],source=origin,
                 matching=a['hit'],nearest=a['ids'][:6],distances=a['d'][:6],gallery=world,
                 mode=mode,key=list(map(float,d)),selected=[bool(keep[k][i]) for k in m.METHODS])
            for i,(q,a,d) in enumerate(zip(requests,attempts,values))]


def sheet(p,images,n):
    check(len(images)>0)
    # Display native low-resolution outputs without smoothing.
    tiled = np.full((((len(images)+n-1)//n)*25,37*n,3),190,dtype=np.uint8)
    for i,x in enumerate(images):
        y,z = divmod(i,n)
        tiled[25*y:25*y+24,37*z:37*z+36] = x
    Image.fromarray(tiled).save(p)


def report(phase,rows,split,data,probes,noise,w,mode):
    targets = m.truth(rows,split,phase)
    label = np.array([rows[i][2] for i in targets])
    groups = dict(scientific=np.tile(np.repeat(label,2),24),
                  seed=np.repeat(model.SEEDS,len(targets)*24),
                  strength=np.tile(np.repeat(model.LEVELS,len(targets)*8),2))
    check(len(groups['seed'])==len(probes)*2)
    idx = m.eligible(rows,split,phase,True)
    matrix = np.full((len(probes)+len(noise),len(data)),np.inf)
    matrix[:,idx] = m.distances(np.concatenate([probes,noise]),data[idx],mode)
    result, arms, flags, details = {},{},{},{}
    for world in ('base','all'):
        visible = m.eligible(rows,split,phase,world=='all')
        requests,attempts,x = m.trial(matrix[:len(probes)],rows,visible,targets)
        tie = [q['tie'] for q in requests]
        work = {}
        stats,keep = m.summarize(tie,attempts,x,groups,work)
        stats['files'] = len(visible)
        details[world] = attempts,keep,x
        arms.update({world+'_'+k:v for k,v in work.items()})
        if world=='all':
            links = m.relationships(rows,visible)
            cert,stats['proof'] = m.certify(requests,links,keep['group'])
            model.dump(w/(mode+'-requests.json'),dict(rows=requests,budget=len(probes)))
            model.dump(w/(mode+'-proof.json'),cert)
            model.dump(w/(mode+'-links.json'),links)
        # No source labels for unconditional samples. Flag by the actual last selected score.
        nulls = []
        for dist in matrix[len(probes):]:
            top = sorted(visible,key=dist.__getitem__)[:6]
            nulls.append(m.rank(top,list(map(float,dist[top])),[r[0] for r in rows]))
        stats['unconditional'] = {}
        for j,k in enumerate(m.METHODS):
            last = work[k][0][len(probes)-1]
            nullkeys = [sha(f'noise-{i}'.encode()) for i in range(len(noise))]
            flags[world,k] = np.array([(d[j],t)<=(x[last,j],tie[last]) for d,t in zip(nulls,nullkeys)])
            stats['unconditional'][k] = int(flags[world,k].sum())
        result[world] = stats
        model.dump(w/(mode+'-'+world+'-log.json'),questions(x,requests,attempts,keep,phase,world,mode))
    changes = m.compare(arms,groups['scientific'])
    result['changes'] = changes
    result['criteria'] = m.decisions(changes,result['all'])
    result['unconditional_flips'] = {k:int((flags['base',k]!=flags['all',k]).sum()) for k in m.METHODS}
    a,b,_ = details['base']
    u,v,scores = details['all']
    prev = np.array([r['hit'] for r in a])
    now = np.array([r['hit'] for r in u])
    fixed = np.array([l['ids'][0]==r['ids'][0] for l,r in zip(a,u)])
    related = np.array([r['sibling'] for r in u])
    lost = prev & b['file'] & ~(now & v['file'])
    gained = now & v['file'] & ~(prev & b['file'])
    result['mechanism'] = dict(lost=int(lost.sum()),gained=int(gained.sum()),
        lost_same_first=int((lost & fixed).sum()),lost_same_first_sibling=int((lost & fixed & related).sum()),
        all_siblings=int(related.sum()),changed_nearest=int((~fixed).sum()),
        lost_restored=int((lost & now & v['group']).sum()),
        grouped_unique=int((now & v['group'] & ~v['file']).sum()),
        grouped_cost=int((now & v['file'] & ~v['group']).sum()))
    # Freeze all linked rows before inspecting examples.
    replay = scores.copy()
    for i,r in enumerate(u):
        if not r['sibling']:
            check(replay[i,1]==replay[i,3])
        else:
            replay[i,1] = m.ratio(r['d'][0],r['d'][2])
    check(np.equal(replay[:,1],scores[:,3]).all())
    check(np.equal(m.selected(m.ordering(replay[:,1],tie),len(probes)),v['group']).all())
    result['mechanism']['matched_intervention'] = len(u)
    examples = []
    for condition in (lost & now & v['group'] & fixed & related,
                      now & v['file'] & ~v['group'], (~now) & v['group'], now & v['group'] & ~v['absolute']):
        found = np.flatnonzero(condition)
        examples.append(int(found[0]) if len(found) else None)
    result['examples'] = examples
    return result


def evaluate(cache,folder,phase):
    check(phase in ('dev','test'))
    rows,split,data,info = model.intake(cache)
    check(json.loads((folder/'fit.json').read_text())['screen']==info)
    if phase=='test':
        lock = json.loads((folder/'dev.json').read_text())
        check(lock['fit']==sha((folder/'fit.json').read_bytes()))
    targets = m.truth(rows,split,phase)
    root = folder/phase
    root.mkdir()
    edits,noise = model.generate(folder,phase,data[targets])
    np.save(root/'edits.npy',edits,allow_pickle=False)
    np.save(root/'samples.npy',noise,allow_pickle=False)
    sheet(root/'unconditional.png',noise,8)
    sheet(root/'first.png',np.concatenate([data[targets]]+[edits[i:i+len(targets)] for i in range(0,len(edits),4*len(targets))]),len(targets))
    result = dict(fit=sha((folder/'fit.json').read_bytes()),names=len({rows[t][2] for t in targets}),
                  records=len(targets),probes=len(edits),samples=len(noise),images=sha(edits.tobytes()),
                  noise=sha(noise.tobytes()))
    for mode in ('structure','rgb'):
        result[mode] = report(phase,rows,split,data,edits,noise,root,mode)
        print('Evaluated',phase,mode, len(edits)*2, 'requests',flush=True)
    model.dump(folder/(phase+'.json'),result)


if __name__=='__main__':
    evaluate(sys.argv[1],Path(sys.argv[2]),sys.argv[3])
