"""Cross-check geometry without the yaw formula or the primary leg finder. Local display data."""
import csv
import io
from math import hypot
import json
from pathlib import Path
from archive import Trials,check,sha
from census import store


def local(row):
    # Gate 1 as recorded in the supplement. Inverse normalized quaternion action.
    w,z = .9848078,-.1736482
    x,y = float(row['px'])+.6,float(row['py'])+.86
    k = w*w+z*z
    return (float(row['t']),((w*w-z*z)*x+2*w*z*y)/k,
            ((w*w-z*z)*y-2*w*z*x)/k,float(row['pz'])-3.68)


def extract(cache,folder):
    data = Trials(cache)
    primary = {}
    for split in ('dev','test'):
        for item in json.loads((folder/('geometry-'+split+'-detail.json')).read_text())['cases']:
            primary[item['file'],item['k']] = item
    duplicate = []
    cases = []
    widest = []
    for i in range(1,187):
        groups = {}
        last = None
        for row in csv.DictReader(io.StringIO(data.bytes(i).decode())):
            u = local(row)
            n = int(float(row['acc_gate_idx']))
            if last and last[0]==u[0]:
                duplicate.append([i,m,n])
            groups.setdefault(n,[]).append(u)
            last,m = u,n
        for count in sorted(groups):
            if not count or count%7:
                continue
            observed = count+1 in groups
            if not observed and (count!=21 or float(row['py'])>=3):
                continue
            end = groups[count+1][0] if observed else groups[count][-1]
            run = groups[count]+groups.get(count+1,[])
            case = primary[i,count]
            check(case['inferred']!=observed and case['record']==end[0])
            check(abs(end[1]-case['distance'])<1.e-12)
            plane = []
            for a,b in zip(run,run[1:]):
                if a[1]<0<=b[1]:
                    plane.append([(x*b[1]-y*a[1])/(b[1]-a[1]) for x,y in zip(a,b)])
            for width,key in ((.725,'crossing'),(.625,'tight')):
                intersection = next((p[0] for p in plane if max(abs(p[2]),abs(p[3]))<width),None)
                t = case[key]
                check(t is None and intersection is None or
                      t is not None and intersection is not None and abs(t-intersection)<1.e-11)
            # Diagnostic only. Neither filter defines the archive counter.
            wide = next((v for v in plane if max(abs(v[2]),abs(v[3]))<1),None)
            if case['crossing'] is None and wide:
                widest.append(dict(file=i,k=count,lateral=wide[2],vertical=wide[3]))
            cases.append(dict(file=i,k=count,measured=observed,t=end[0],x=end[1],
                              plane=case['crossing'],wide=bool(wide),
                              point=end[1]>.05 and max(abs(end[2]),abs(end[3]))<1.,
                              path=[[round((r[0]-end[0])*1000,3),round(r[1]*100,3)] for r in run
                                    if end[0]-.16<=r[0]<=end[0]]))
    check(len(primary)==len(cases))
    result = dict(duplicate_ticks=duplicate,wide_only=widest)
    for state,name in ((False,'inferred'),(True,'recorded')):
        group = [r for r in cases if r['measured']==state]
        result[name] = dict(n=len(group),center=sum(r['plane'] is not None for r in group),
                            wider=sum(r['wide'] for r in group),point=sum(r['point'] for r in group))
    study = folder/'legs.json'
    store(study,cases)
    result['digest'] = sha(study.read_bytes())
    store(folder/'secondary.json',result)
    print('Verified',len(cases),'leg endpoints by independent grouping and quaternion projection',flush=True)
    return cases
