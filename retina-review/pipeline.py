"""Stages for a private local PAPILA replay. Never send the cache or output directory to a server."""
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
import numpy as np

import archive
import measure
import provenance
import review
import spatial

ROOT = Path(__file__).resolve().parent
CODE = ['archive.py','measure.py','segment.py','review.py','provenance.py','pixel.py','spatial.py',
        'intake.py','ingestion.md','audit.py','pipeline.py','run.py','protocol.md','design.md','comparisons.md','integrity.md',
        'requirements.txt','sources.json']
LEARNED = ['seed41.npz','seed79.npz','templates.npz','development.json']


def require(flag,message):
    if not flag:
        raise ValueError(message)


def write(path,obj):
    with path.open('x') as f:
        json.dump(obj,f,sort_keys=True,allow_nan=False,indent=2)
        f.write('\n')


def read(path):
    return json.loads(path.read_text())


def check_environment():
    for line in (ROOT/'requirements.txt').read_text().splitlines():
        k,v = line.split('==')
        require(version(k).split('+')[0]==v,'Version differs for '+k)


def verify_cache(cache):
    # No inventory paths from a user-supplied cache are used until validated.
    tracking = read(cache/'progress.json')
    require(len(tracking)==2928,'Source member count')
    for name,v in tracking.items():
        require(re.fullmatch(r'RET[0-9]{3}(OD|OS)\.(raw|marked|disc[12]|cup[12])',name),'Invalid member')
        require(len(v)==2 and all(re.fullmatch(r'[0-9a-f]{64}',h) for h in v),'Malformed source receipt')
    expected = read(ROOT/'sources.json')
    for column,field in enumerate(['source','transformed']):
        h = archive.digest(''.join(tracking[k][column] for k in sorted(tracking)).encode())
        require(h==expected[field],field+' hash mismatch')
    participants = set()
    keys = set()
    for arm in measure.ARMS:
        eyes = measure.ids(cache,arm)
        ids = {key[:-2] for key in eyes}
        require(not participants.intersection(ids),'Participant crossover')
        participants.update(ids)
        keys.update(eyes)
    require(len(participants)==244 and len(keys)==488,'Incomplete cohort')
    require({k+'.'+t for k in keys for t in ('raw','marked','cup1','cup2','disc1','disc2')}==set(tracking),
            'Missing reference pair')
    for key,pair in tracking.items():
        if key.endswith('.marked') and measure.group(key)=='fit':
            # Display copies of training photos are discarded after conversion where possible.
            continue
        f = cache/key
        require(f.is_file() and not f.is_symlink() and f.stat().st_size<=1300000
                and archive.digest(f.read_bytes())==pair[1],'Missing or modified private file')
    return expected


def templates(cache):
    counts = np.zeros((2,2,measure.H,measure.W),dtype=np.float64)
    for row,key in enumerate(measure.ids(cache,'fit')):
        counts[row%2] += measure.references(cache,key).mean(0)
    masks = np.zeros_like(counts,dtype=bool)
    for side in range(2):
        for structure in range(2):
            votes = counts[side,structure].ravel()
            n = round(float(votes.sum())/measure.COUNTS['fit'])
            order = np.argsort(-votes,kind='stable')
            masks[side,structure].ravel()[order[:n]] = True
    return masks


def evaluate(cache,arm,models,avg,sides,threshold=None,baseline=None):
    cut,curve,rows,signals = review.assess(cache,arm,models,avg,threshold)
    rows['side_template'] = [review.metrics(sides[i%2],measure.references(cache,k))
                             for i,k in enumerate(measure.ids(cache,arm))]
    if baseline is None:
        require(arm=='development','Missing frozen single-signal selection')
        baseline = review.select(rows,signals)
    record = review.summarize(rows,signals,baseline)
    record['best_observed_control'] = min([*review.SIGNALS,'uniform'],
                                         key=lambda k:(-record['queue'][k]['caught'],k))
    return dict(cut=cut,curve=curve,mask_review=record),rows,signals


def lock(folder):
    return {k:archive.digest((base/k).read_bytes()) for base,files in [(ROOT,CODE),(folder,LEARNED)]
            for k in files}


def develop(cache,folder):
    check_environment()
    source = verify_cache(cache)
    folder.mkdir(parents=True,exist_ok=False)
    import segment
    import audit
    segment.setup()
    images,targets,average = segment.pack(cache)
    require(len(images)==292 and targets.shape==(292,2,128,168),'Training partition')
    histories,models = {},[]
    for seed in segment.SEEDS:
        net,losses = segment.fit(images,targets,seed)
        path = folder/f'seed{seed}.npz'
        segment.save(net,path)
        restored = segment.load(path)
        x = np.stack([segment.original(cache,k) for k in measure.ids(cache,'fit')[:2]])
        np.testing.assert_array_equal(segment.predict(net,x),segment.predict(restored,x))
        histories[str(seed)] = losses
        models.append(restored)
    del images,targets
    sides = templates(cache)
    np.savez(folder/'templates.npz',avg=average,sides=sides)
    result,rows,signals = evaluate(cache,'development',models,average,sides)
    audit.verify(result['mask_review'],rows,signals,development=True)
    scores,band = provenance.paired(cache,'development')
    extra = spatial.table(cache,'development')
    rules = spatial.choose(scores,extra)
    result.update(archive=source,loss=histories,rules=rules,parameters=sum(v.numel() for v in net.parameters()),
                  integrity=provenance.score(scores,band,rules['primary']),
                  additional=spatial.analyze(scores,extra,rules))
    write(folder/'development.json',result)
    write(folder/'locked.json',lock(folder))
    print('Frozen development cuts',result['cut'],'control',result['mask_review']['baseline'],flush=True)
    return result


def challenge(cache,folder):
    check_environment()
    require(read(folder/'locked.json')==lock(folder),'Changed code, study or learned artifact')
    require(not (folder/'test.json').exists(),'Use a fresh run')
    verify_cache(cache)
    import segment
    import audit
    segment.setup()
    dev = read(folder/'development.json')
    models = [segment.load(folder/f'seed{seed}.npz') for seed in segment.SEEDS]
    with np.load(folder/'templates.npz',allow_pickle=False) as z:
        result,rows,signals = evaluate(cache,'test',models,z['avg'],z['sides'],
                                       dev['cut'],dev['mask_review']['baseline'])
    require(result['curve']=={},'Threshold selection on reserved cases')
    audit.verify(result['mask_review'],rows,signals,development=False)
    scores,band = provenance.paired(cache,'test')
    rules = dev['rules']
    result.update(integrity=provenance.score(scores,band,rules['primary']),
                  additional=spatial.analyze(scores,spatial.table(cache,'test'),rules),
                  split=provenance.split_demo(cache))
    import intake
    result['intake'] = intake.stress(cache)
    write(folder/'test.json',result)
    print('Mask and review gates',result['mask_review']['gates'],'image audit',result['integrity']['passes'])
    return result
