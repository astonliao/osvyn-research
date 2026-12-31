"""Fail-closed offline split audit for a single authorized archive. Print aggregate counts only."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from PIL import Image
import numpy as np
import archive
import measure
import pipeline
import pixel


def token(a):
    if a.shape!=(242,322,3) or a.dtype!=np.uint8:
        raise ValueError('Incorrect data representation')
    return 'scaled-'+hashlib.sha256(a.tobytes()).hexdigest()


def fingerprint(b):
    if len(b)>2000000:
        raise ValueError('Unexpected file size')
    with Image.open(io.BytesIO(b)) as im:
        if im.format not in ('JPEG','PNG') or im.mode!='RGB' or getattr(im,'n_frames',1)!=1:
            raise ValueError('Unsupported input')
        if im.size==(2576,1934) and im.format=='JPEG':
            return 'original-'+archive.digest(b)
        if im.size!=(322,242):
            raise ValueError('Unexpected image dimensions')
        return token(np.array(im))


def enter(mapping,key,value):
    if key in mapping and mapping[key]!=value:
        raise ValueError('Ambiguous source identity')
    mapping[key] = value


def approved(cache):
    pipeline.verify_cache(cache)
    hashes = pipeline.read(cache/'progress.json')
    out = {}
    for key,record in hashes.items():
        if key.endswith('.raw'):
            a = measure.image(cache/key)
            for digest in ('original-'+record[0],token(a),token(pixel.jpeg(a))):
                enter(out,digest,key[:-4])
    return out


def audit(manifest,allowed):
    decisions,seen,people = set(),{},{}
    total,unknown,duplicate = 0,0,0
    with manifest.open(encoding='utf-8-sig',newline='') as f:
        r = csv.reader(f,strict=True)
        if next(r,[])!=['file','partition']:
            raise ValueError('Use the two required fields')
        for row in r:
            if len(row)!=2 or row[1] not in ('train','validation','test'):
                raise ValueError('Unexpected partition or field count')
            rel = Path(row[0])
            if len(rel.parts)!=1 or rel.is_absolute() or rel.name in ('.','..'):
                raise ValueError('Use adjacent files only')
            path = manifest.parent/rel
            if path.is_symlink() or not path.is_file() or path.stat().st_size>2000000:
                raise ValueError('Expected a small regular file')
            total += 1
            source = allowed.get(fingerprint(path.read_bytes()))
            if source is None:
                unknown += 1
                continue
            if source in seen:
                duplicate += 1
            seen[source] = row[1]
            person = source[:-2]
            if people.setdefault(person,row[1])!=row[1]:
                decisions.add(person)
    return dict(files=total,unverified=unknown,repeated_eyes=duplicate,
                people_crossing=len(decisions),passed=bool(total and not (decisions or unknown or duplicate)))


def stress(cache):
    # No image-derived patient keys. Only known, exact within-collection transformations.
    pipeline.verify_cache(cache)
    hashes = pipeline.read(cache/'progress.json')
    indexes = [{},{},{}]
    for k,r in hashes.items():
        if k.endswith('.raw'):
            a = measure.image(cache/k)
            options = ('original-'+r[0],token(a),token(pixel.jpeg(a)))
            for j,index in enumerate(indexes):
                for value in options[:j+1]:
                    enter(index,value,k[:-4])
    records = {}
    for key in measure.ids(cache,'test'):
        for tag in ['raw','marked']:
            name = key+'.'+tag
            a = measure.image(cache/name)
            buf = io.BytesIO()
            Image.fromarray(a).save(buf,'JPEG',quality=72)
            options = ['original-'+hashes[name][0],fingerprint((cache/name).read_bytes()),
                       token(pixel.jpeg(a)),fingerprint(buf.getvalue())]
            for condition,value in zip(['source','reduced','jpeg80','jpeg72'],options):
                row = records.setdefault(condition,[[0,0,0] for _ in indexes])
                for j,index in enumerate(indexes):
                    if tag=='marked':
                        row[j][2] += int(value in index)
                    elif index.get(value)==key:
                        row[j][0] += 1
                    elif value not in index:
                        row[j][1] += 1
                    else:
                        raise ValueError('Unexpected source collision')
    passed = all(records[k][-1]==[102,0,0] for k in ('source','reduced','jpeg80'))
    return dict(counts=records,passes=passed,keys=[len(index) for index in indexes],
                methods=['source','source_plus_reduced','source_plus_reduced_and_jpeg80'],
                fields=['accepted_original','held_original','accepted_display'])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('manifest',type=Path)
    args = p.parse_args()
    try:
        result = audit(args.manifest,approved(args.cache))
    except Exception:
        raise SystemExit('Audit incomplete. Verify local files, formats and the trusted cache. Do not proceed.')
    print(json.dumps(result,sort_keys=True))
    if not result['passed']:
        raise SystemExit(1)
