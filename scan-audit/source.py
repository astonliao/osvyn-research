"""Optional rebuild of anonymized count summaries from the challenge example."""
import bisect
import collections
import csv
import gzip
import hashlib
import heapq
import json
import pathlib
import subprocess
import sys
import tempfile

BASE = ('https://huggingface.co/Lien-Feng/Lightweight-2-5D-LUNA16/resolve/'
        'c3f98a1ff1410781aaddf8b07773e2a34dc02cd2/official_assets/evaluationScript/')
FILES = {
    'annotations/annotations.csv':'db9adb75b381f3e95b1f601d9b63f2e42bd6536ab5a06dc539c5ec8a4005cec7',
    'annotations/seriesuids.csv':'fb1ea82af75b4cb4a5b52ad2e420894d5a15ccbfdb53bcd785336387fc1f5dba',
    'annotations/annotations_excluded.csv':'73a5c139257294fe45a68620ed1b2cf383ba8b22af1501d2f498abbd6b802c25',
    'exampleFiles/submission/sampleSubmission.csv.gz':'8fe18a6b76bdea5e7dcd895bfbad9719bf2c1142f3785afdab9fe72553f4b50f',
}


def prepare(d, download):
    for name, digest in FILES.items():
        path = d / pathlib.Path(name).name
        if download:
            subprocess.run(['curl','-q','-fsSL','--max-time','90','--max-filesize','13000000',
                            BASE+name,'-o',str(path)],check=True)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError('source changed')
    scans = (d/'seriesuids.csv').read_text().splitlines()
    if len(set(scans))!=888 or len(scans)!=888:
        raise ValueError('scan count')
    ref = {s:[] for s in scans}
    hits = {s:[] for s in scans}
    unknown = {s:[] for s in scans}
    ignored = {s:[] for s in scans}
    for filename, groups in [('annotations.csv',ref),('annotations_excluded.csv',ignored)]:
        with (d/filename).open() as f:
            for key,x,y,z,diam in list(csv.reader(f))[1:]:
                radius = float(diam)/2
                if radius<0:
                    if groups is ref or radius != -0.5:
                        raise ValueError('unexpected sentinel')
                    unknown[key].append((float(x),float(y),float(z)))
                    continue
                groups[key].append((float(x),float(y),float(z),radius**2))
                if groups is ref:
                    hits[key].append(None)
    # Only the highest false marks can affect this budget. Verify truncation in every resample.
    high = []
    total = fp = original = omitted = 0
    reported = set()
    with gzip.open(d/'sampleSubmission.csv.gz','rt') as f:
        rows = csv.reader(f)
        next(rows)
        for key,x,y,z,confidence in rows:
            x,y,z,score = map(float,(x,y,z,confidence))
            total += 1
            reported.add(key)
            matched = False
            for i,(a,b,c,r2) in enumerate(ref[key]):
                if (x-a)**2+(y-b)**2+(z-c)**2<r2:
                    matched = True
                    prev = hits[key][i]
                    if prev is None or score>prev:
                        hits[key][i] = score
            if matched:
                continue
            if any((x-a)**2+(y-b)**2+(z-c)**2<r2 for a,b,c,r2 in ignored[key]):
                continue
            omitted += 1
            distance = min(((x-a)**2+(y-b)**2+(z-c)**2
                            for a,b,c in unknown[key] if abs(x-a)<=5), default=float('inf'))
            if distance >= 25:
                original += 1
            if distance < 0.25:
                continue
            fp += 1
            if len(high)<15000:
                heapq.heappush(high,(score,key))
            elif score>high[0][0]:
                heapq.heapreplace(high,(score,key))
    check = (len(reported),sum(map(len,hits.values())),total,
             sum(v is not None for seq in hits.values() for v in seq),fp)
    if check!=(888,1186,551065,1120,548420):
        raise ValueError('example totals mismatch',check)
    boundary = high[0][0]
    thresholds = sorted({-v for seq in hits.values() for v in seq if v is not None and v>boundary})
    false_steps = collections.defaultdict(list)
    for v,key in high:
        if v>boundary:
            false_steps[key].append(bisect.bisect_left(thresholds,-v))
    profiles = []
    for key, seq in hits.items():
        true_steps = sorted(bisect.bisect_left(thresholds,-v) for v in seq if v is not None and v>boundary)
        profiles.append([len(seq),true_steps,sorted(false_steps[key])])
    return dict(steps=len(thresholds),profiles=sorted(profiles),totals=check,
                original=original, omitted=omitted, unknown=sum(map(len,unknown.values())))


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        folder = pathlib.Path(sys.argv[1] if len(sys.argv)>1 else tmp)
        print(json.dumps(prepare(folder,len(sys.argv)==1),separators=(',',':')))
