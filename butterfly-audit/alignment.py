"""Paired ablation after full-frame development failed. See alignment.md."""
from pathlib import Path
import json
import sys
import tempfile
import numpy as np
import audit
import independent
import measure as m
import source
import transfer
import view
from source import sha,check
from diffusion import dump,LEVELS,SEEDS


def shifted(x,dx):
    y = np.full_like(x,255)
    y[:,:,max(0,dx):min(36,36+dx)] = x[:,:,max(0,-dx):min(36,36-dx)]
    return y


def crop(a,side):
    b = a.copy()
    check(side in ('left','right'))
    if side=='right':
        b[:,:,28:] = 255
    else:
        b[:,:,:8] = 255
    return b


def grids(q,bank,side):
    """Evaluate the zero offset once, then share it with the minimum over nine."""
    x = crop(q,side)
    first = m.distances(x,crop(bank,side),'structure')
    registered = first.copy()
    for offset in (-4,-3,-2,-1,1,2,3,4):
        np.minimum(registered,m.distances(x,crop(shifted(bank,offset),side),'structure'),out=registered)
    oracle = []
    for sample in (0,len(q)//2,len(q)-1):
        start,end = (0,28) if side=='right' else (8,36)
        base = np.pad(bank,((0,0),(0,0),(4,4),(0,0)),constant_values=255)
        distances = []
        query = np.full_like(q[sample],255)
        query[:,start:end] = q[sample,:,start:end]
        for i in range(9):
            ref = np.full_like(bank,255)
            ref[:,:,start:end] = base[:,:,start+i:end+i]
            distances.append(independent.score(query,ref,'structure'))
        np.testing.assert_allclose(distances[4],first[sample],rtol=1e-8,atol=1e-8)
        np.testing.assert_allclose(np.min(distances,0),registered[sample],rtol=1e-8,atol=1e-8)
        oracle.append(sample)
    return first*np.sqrt(36/28),registered*np.sqrt(36/28)


def evaluate(rows,split,phase,targets,dist,real,for_view):
    names = np.array([rows[i][2] for i in targets])
    repeats = 1 if real else 24
    meta = dict(scientific=np.tile(np.repeat(names,2),repeats))
    if not real:
        meta.update(seed=np.repeat(SEEDS,len(targets)*24),
                    strength=np.tile(np.repeat(LEVELS,len(targets)*8),2))
    out,arms = {},{}
    for arm in ('base','all'):
        idx = m.eligible(rows,split,phase,arm=='all')
        if real:
            # Same deterministic tie stream as the real-view experiment.
            requests,attempts,x = [],[],[]
            rng = np.random.default_rng(3117)
            ids = [r[0] for r in rows]
            for i,j in enumerate(targets):
                coin = int(rng.integers(2))
                for present in (True,False):
                    top = sorted((k for k in idx if present or ids[k]!=ids[j]),
                                 key=dist[i].__getitem__)[:6]
                    d = list(map(float,dist[i,top]))
                    attempts.append(dict(hit=ids[top[0]]==ids[j],sibling=ids[top[0]]==ids[top[1]],
                                         present=present))
                    requests.append(dict(tie=sha(f'{i}-{int(present)^coin}'.encode()),d=d[:3],
                                         files=[m.token(rows[k]) for k in top[:3]]))
                    x.append(m.rank(top,d,ids))
            x = np.array(x)
        else:
            requests,attempts,x = m.trial(dist,rows,idx,targets)
        keys = [q['tie'] for q in requests]
        rep = {}
        stats,keep = m.summarize(keys,attempts,x,meta,rep)
        arms.update({arm+'_'+k:r for k,r in rep.items()})
        if arm=='all':
            cert,stats['proof'] = m.certify(requests,m.relationships(rows,idx),keep['group'])
            siblings = np.array([q['sibling'] for q in attempts[::2]])
            stats['runner_up'] = int(siblings.sum())
            if for_view:
                for tag,content in (('proof',cert),('links',m.relationships(rows,idx)),
                                    ('requests',dict(rows=requests,budget=len(dist)))):
                    dump(for_view/('structure-'+tag+'.json'),content)
        if for_view:
            dump(for_view/('structure-'+arm+'-log.json'),
                 audit.questions(x,requests,attempts,keep,phase,arm,'registered'))
        out[arm] = stats
    out['changes'] = m.compare(arms,meta['scientific'])
    if not real:
        out['criteria'] = m.decisions(out['changes'],out['all'])
    for arm in ['base','all']:
        for r in out[arm]['methods'].values():
            groups = r['by'].pop('scientific')
            r['scientific_digest'] = sha(json.dumps(groups,sort_keys=True).encode())
    return out,siblings


def paired(names,results):
    labels,group = np.unique(names,return_inverse=True)
    weights = np.random.default_rng(935).multinomial(
        len(labels),np.full(len(labels),1/len(labels)),size=5000)[:,group]
    r = {}
    target = results['right_search'].astype(int)
    for name,v in results.items():
        diff = target-v.astype(int)
        dd = 100*(weights*diff).sum(1)/weights.sum(1)
        r[name] = [float(100*diff.mean()),*np.percentile(dd,[2.5,97.5]).tolist()]
    return r


def run(cache,folder,phase):
    check(phase in ('dev','test'))
    root = folder/phase
    primary = json.loads((folder/(phase+'.json')).read_text())
    edits = np.load(root/'edits.npy',allow_pickle=False)
    check(sha(edits.tobytes())==primary['images'])
    rows = source.catalog()
    parts = source.parts(rows)
    targets = m.truth(rows,parts,phase)
    views = transfer.load(cache,False)
    other = np.stack([views[rows[i][0]] for i in targets])
    gallery = np.stack([np.asarray(im) for im in source.images(cache)])
    idx = m.eligible(rows,parts,phase,True)
    all_queries = np.concatenate([edits,other])
    results = {'edits':{},'photos':{}}
    siblings = {'edits':{},'photos':{}}
    source_log = json.loads((root/'structure-all-log.json').read_text())
    siblings['edits']['full'] = np.array([rows[a['nearest'][0]][0]==rows[a['nearest'][1]][0]
                                         for a in source_log[::2]])
    results['full_runner_up'] = int(siblings['edits']['full'].sum())
    paired_root = folder/('registered-'+phase)
    paired_root.mkdir()
    for side in ('left','right'):
        for label,distances in zip(('fixed','search'),grids(all_queries,gallery[idx],side)):
            key = side+'_'+label
            distances_all = np.full((len(all_queries),len(gallery)),np.inf)
            distances_all[:,idx] = distances
            for tag,probe in [('edits',distances_all[:len(edits)]),('photos',distances_all[len(edits):])]:
                path = paired_root if tag=='edits' and key=='right_search' else None
                results[tag][key],siblings[tag][key] = evaluate(rows,parts,phase,targets,probe,tag=='photos',path)
            print('Verified exact offsets',phase,key,flush=True)
    for tag in ('edits','photos'):
        names = np.tile([rows[t][2] for t in targets],24 if tag=='edits' else 1)
        gap = paired(names,siblings[tag])
        z = results[tag]['right_search']
        z['runner_up_gains'] = gap
        z['gate_one'] = bool(z['all']['runner_up']>=.30*len(names) and
                            all(gap[k][0]>=10 and gap[k][1]>0 for k in ('left_search','right_fixed')))
        d,g = z['changes']['all_file-base_file'],z['changes']['all_group-all_file']
        z['gate_two'] = d[0]<=-5 and d[2]<0 and g[0]>=5 and g[1]>0
    out = folder/('alignment-'+phase+'.json')
    dump(out,results)
    if phase=='test':
        with tempfile.TemporaryDirectory() as tmp:
            sub = Path(tmp)
            (sub/'test').mkdir()
            for k in ('structure-base-log.json','structure-all-log.json'):
                (sub/'test'/k).write_bytes((paired_root/k).read_bytes())
            for k in ('edits.npy','unconditional.png'):
                (sub/'test'/k).write_bytes((root/k).read_bytes())
            (sub/'test.json').write_bytes((folder/'test.json').read_bytes())
            view.example(cache,sub)
            document = (sub/'inspect.html').read_text().replace('Osvyn Research / Image provenance',
                'Osvyn Research / Registered comparison').replace('These probes start',
                'This follow-up ignores the right eight columns and searches nine horizontal positions. These probes start')
            (folder/'registered.html').write_text(document)
    return out


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
