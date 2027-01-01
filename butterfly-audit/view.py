"""A local visual audit. Only the selected real cases and unconditional controls are embedded."""
import base64
import io
import json
from pathlib import Path
import sys

from PIL import Image
import numpy as np
from source import images,catalog,check,sha

HERE = Path(__file__).resolve().parent


def example(cache,folder):
    data = folder/'test'
    records = catalog()
    pics = images(cache)
    origin = {r[0]:i for i,r in enumerate(records) if r[1]=='001'}
    base,full = [json.loads((data/f'structure-{s}-log.json').read_text()) for s in ('base','all')]
    result = json.loads((folder/'test.json').read_text())
    edits = np.load(data/'edits.npy',allow_pickle=False)
    check(sha(edits.tobytes())==result['images'])
    def png(im):
        buf = io.BytesIO()
        im.save(buf,format='PNG')
        return base64.b64encode(buf.getvalue()).decode()
    cases = {}
    for i,(a,r) in enumerate(zip(base,full)):
        old,now = a['selected'],r['selected']
        first,second,third = r['nearest'][:3]
        same = records[first][0]==records[second][0]
        key = None
        if r['matching'] and now[3] and not now[1]:
            key = 'Recovered by grouping'
        elif r['matching'] and now[1] and not now[3]:
            key = 'Lost after grouping'
        elif not r['matching'] and now[3]:
            key = 'False lead with source present' if r['scope'] else 'False lead after withdrawal'
        elif r['matching'] and now[0] and not now[3]:
            key = 'Absolute distance wins'
        elif a['matching'] and old[1] and not now[1]:
            key = 'Lost after gallery growth'
        if key is None or len(cases.setdefault(key,[]))>=8:
            continue
        ids = [origin[r['root']],first,second,third]
        cards = [[records[j][0],records[j][1],records[j][2],png(pics[j])] for j in ids]
        cases[key].append(dict(row=i,probe=png(Image.fromarray(edits[i//2])),files=cards,
             score=r['key'],dist=r['distances'][:3],selected=now,old=old,link=same,hit=r['matching'],
             scope=r['scope'],key=key))
    check(cases)
    context = json.dumps(dict(cases=cases,record_count=result['records'],reviews=result['probes'],
                        noise=base64.b64encode((data/'unconditional.png').read_bytes()).decode())).replace('<',r'\u003c')
    out = (HERE/'view.template').read_text().replace('DATA_HERE',context)
    (folder/'inspect.html').write_text(out)
    print('Viewer cases',sum(map(len,cases.values())),len(cases),'categories')


if __name__=='__main__':
    example(sys.argv[1],Path(sys.argv[2]))
