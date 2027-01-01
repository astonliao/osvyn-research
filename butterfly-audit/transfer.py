"""Held-out paired commands for a real photograph of the same catalog specimen."""
from pathlib import Path
import json
import re
import sys

import numpy as np
import source as s
import measure as m

HERE = Path(__file__).resolve().parent
check = s.check


def candidates():
    return [line.split('\t') for line in (HERE/'views.tsv').read_text().splitlines()]


def confirm():
    expected = {v[0]:v for v in candidates()}
    seen = {}
    for key in sorted(set(v[2] for v in expected.values())):
        check(re.fullmatch('[0-9a-f]{2}',key))
        block = s.read(s.META+key+'.txt',4<<20)
        for rec in map(json.loads,block.splitlines()):
            data = rec['content']
            fields = data['freetext'].get('identifier',[])
            for ident in fields:
                usnm = ident.get('content')
                if ident.get('label')!='USNM Number' or usnm not in expected:
                    continue
                d = data['descriptiveNonRepeating']
                for v in d.get('online_media',{}).get('media',[]):
                    if v.get('type')=='Images' and re.search(r'_002(?:-000001)?$',v['id']):
                        check(usnm not in seen and v['usage']['access']==d['metadata_usage']['access']=='CC0')
                        check(rec['url']=='edanmdm:nmnheducation_'+expected[usnm][3])
                        seen[usnm] = [usnm,v['idsId'],key,expected[usnm][3]]
    check(seen=={k:v[:4] for k,v in expected.items()})
    print('Confirmed all 41 other views and CC0 terms',flush=True)


def load(folder,online):
    rows = s.catalog()
    links = {v[0]:v[4] for v in rows if v[1]=='Mask'}
    views = {}
    if online:
        confirm()
    for usnm,ark,key,record,checksum in candidates():
        check(usnm not in views and links[usnm]==record)
        check(re.fullmatch('ark:/65665/m3[0-9a-f]{32}',ark))
        p = folder/(ark.split('/')[-1]+'.jpg')
        if online and not p.exists():
            raw = s.read(s.IMAGE+ark+'&max_w=160',256000,'image/jpeg')
            check(s.sha(raw)==checksum)
            p.write_bytes(raw)
        raw = p.read_bytes()
        check(s.sha(raw)==checksum)
        views[usnm] = np.asarray(s.decode(raw))
    check(len(links)==len(views)==41)
    return views


def score(rows,idx,keys,bank,queries,mode):
    ids = [v[0] for v in rows]
    mat = m.distances(queries,bank[idx],mode)
    attempts,asks,scores = [],[],[]
    rng = np.random.default_rng(3117)
    for i,usnm in enumerate(keys):
        coin = int(rng.integers(2))
        for allowed in (True,False):
            order = [(float(x),j) for x,j in zip(mat[i],idx) if ids[j]!=usnm or allowed]
            order.sort()
            ds,near = zip(*order[:6])
            tie = s.sha(f'{i}-{int(allowed)^coin}'.encode())
            asks.append(dict(tie=tie,d=list(ds[:3]),files=[m.token(rows[j]) for j in near[:3]]))
            attempts.append(dict(hit=ids[near[0]]==usnm,present=allowed))
            scores.append(m.rank(near,ds,ids))
    return asks,attempts,np.array(scores)


def evaluate(cache,work,phase,online=False):
    check(phase in ('dev','test'))
    views = load(cache,online)
    rows = s.catalog()
    parts = s.parts(rows)
    gallery = np.stack([np.asarray(im) for im in s.images(cache)])
    known = {s.sha(pic.tobytes()) for pic in gallery}
    check(len(known)==263)
    keys = [rows[i][0] for i in m.truth(rows,parts,phase)]
    queries = np.stack([views[k] for k in keys])
    query_hash = {s.sha(x.tobytes()) for x in queries}
    check(not query_hash & known and len(query_hash)==len(keys),'duplicate query')
    outside = gallery[[i for i,part in enumerate(parts) if part!=phase]]
    check(m.distances(queries,outside,'rgb').min()>=3,'cross-split near copy')
    other = np.stack([img for k,img in views.items() if k not in keys])
    check(m.distances(queries,other,'rgb').min()>=3,'related transfers')
    scientific = np.repeat([next(r[2] for r in rows if r[0]==key) for key in keys],2)
    result = dict(probes=len(keys),names=len(set(scientific)),phase=phase,grid=s.sha(queries.tobytes()))
    for mode in ('structure','rgb'):
        arms = {}
        detail = result[mode] = {}
        for name in ('base','all'):
            idx = m.eligible(rows,parts,phase,name=='all')
            req,attempts,x = score(rows,idx,keys,gallery,queries,mode)
            rep = {}
            stats,keep = m.summarize([q['tie'] for q in req],attempts,x,dict(scientific=scientific),rep)
            arms.update({name+'_'+k:v for k,v in rep.items()})
            if name=='all':
                cert,stats['proof'] = m.certify(req,m.relationships(rows,idx),keep['group'])
            stats['recovered'] = [k for i,k in enumerate(keys) if attempts[2*i]['hit'] and
                                  keep['group'][2*i] and not keep['file'][2*i]]
            stats['lost'] = [k for i,k in enumerate(keys) if attempts[2*i]['hit'] and
                             keep['file'][2*i] and not keep['group'][2*i]]
            detail[name] = stats
        changes = detail['changes'] = m.compare(arms,scientific)
        fall = changes['all_file-base_file']
        gain = changes['all_group-all_file']
        detail['passed'] = bool(fall[0]<=-5 and fall[2]<0 and gain[0]>=5 and gain[1]>0 and
                                changes['all_group-all_absolute'][0]>=0)
    path = work/('other-'+phase+'.json')
    path.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n')
    print('Verified other views',phase,len(keys),'queries',flush=True)
    return path


if __name__=='__main__':
    evaluate(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],'--online' in sys.argv[4:])
