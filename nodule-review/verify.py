"""Rebuild every image-block identity before allowing any training or evaluation."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
from inputs import candidates,subjects,partitions,references
from intake import check,sha
from scans import save,ZIPS


def audit(cache,blocks):
    ref = references(cache)
    patients = subjects(cache,ref)
    table,split = partitions(cache,patients)
    points = candidates(cache,table)
    report = {}
    seen = {}
    for i in range(4):
        where = blocks/str(i)
        receipt = json.loads((where/'receipt.json').read_text())
        pin = ZIPS['subset%d.zip'%i]
        check(receipt['bytes']==pin['size'] and receipt['md5']==pin['md5'] and receipt['subset']==i)
        check(receipt['directory']==sha((cache/('tail%d.bin'%i)).read_bytes()))
        records = receipt['members']
        check(sum(a==i for a,b in table.values())==len(records)==len(list(where.glob('*.bin'))))
        for code,(sub,j) in table.items():
            if sub!=i:
                continue
            m = records[j]
            check(m['raw'] not in seen,'duplicate image volume')
            seen[m['raw']] = split[code]
            row = points[code]
            check(m['positions']==len(row) and not m['outside'])
            check(m['centers']==sha(row[:,:3].tobytes()))
            raw = (where/('%03d.bin'%j)).read_bytes()
            check(sha(raw)==m['features'] and len(raw)==len(row)*111)
        report[str(i)] = dict(receipt=sha((where/'receipt.json').read_bytes()),
                sha256=receipt['sha256'],size=receipt['bytes'],images=len(records),
                candidates=sum(v['positions'] for v in records),
                reflected=sum(min(v['orientation'])<0 for v in records),
                padded=np.sum([v['padded'] for v in records],axis=0).tolist(),
                outside=sum(v['outside'] for v in records))
    check(len(seen)==len(table))
    result = dict(planes=report,scans=len(table),patients=len(set(patients[k] for k in table)),
                  assignments=sha(json.dumps(sorted(split.items())).encode()),
                  unique_volumes=len(seen),total=sum(z['size'] for z in report.values()),
                  carried=sum(split[k]=='held' and i<2 for k,(i,j) in table.items()))
    for name in ['fit','dev','held']:
        cohort = [k for k in table if split[k]==name]
        result[name] = dict(scans=len(cohort),patients=len({patients[k] for k in cohort}),
                            candidates=sum(len(points[k]) for k in cohort))
    check(sum(result[i]['patients'] for i in ('fit','dev','held'))==result['patients'])
    return result


if __name__=='__main__':
    import sys
    mapping = audit(Path(sys.argv[1]),Path(sys.argv[2]))
    save(Path(sys.argv[3]),mapping)
    print('Verified unique images and patient groups',mapping['scans'],mapping['patients'])
