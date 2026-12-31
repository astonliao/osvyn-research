import json
import sys
import pathlib
import random
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from score import group,evaluate

POLICIES = ('runs','any','missing')


def summarize(data, offsets, smap):
    totals = {p:dict(detected=0,false=0,repeat=0,delay_sum=0,worst=0,
                     changed_events=0,delayed=0) for p in POLICIES}
    exposures, paired = [], []
    for ch in data:
        n = ch['n']
        positive = sorted({i for a,b in ch['predicted'] for i in range(a,b+1)})
        delta = 0
        for offset in offsets:
            missing = set() if offset is None else set(range(offset,n,31))
            observed = [t for t in positive if t not in missing]
            for p in POLICIES:
                r = evaluate(ch['truth'],group(observed,missing,p))
                hits = r['detected']
                if p=='runs':
                    reference = hits
                    delta += r['false']+r['repeat']
                if p=='missing':
                    delta -= r['false']+r['repeat']
                m = totals[p]
                m['changed_events'] += len(reference.keys() ^ hits.keys())
                m['delayed'] += sum(hits[i]>reference[i] for i in hits.keys() & reference.keys())
                m['detected'] += len(hits)
                for key in ('false','repeat'):
                    m[key] += r[key]
                m['delay_sum'] += sum(hits.values())
                m['worst'] = max(m['worst'],max(hits.values(),default=0))
        exposures.append(n*len(offsets))
        paired.append(delta)
    denominator = sum(len(c['truth']) for c in data)*len(offsets)
    unit = 1440 if smap else 1000
    for m in totals.values():
        m['mean_delay'] = round(m['delay_sum']/m['detected'],5) if m['detected'] else None
        m['recall'] = round(m['detected']/denominator,6) if denominator else None
        m['unmatched_rate'] = round(unit*(m['false']+m['repeat'])/sum(exposures),6)
        m['zero_overlap_rate'] = round(unit*m['false']/sum(exposures),6)
    rng = random.Random(617)
    vals = []
    for _ in range(2000):
        ix = rng.choices(range(len(data)),k=len(data))
        vals.append(unit*sum(paired[i] for i in ix)/sum(exposures[i] for i in ix))
    vals.sort()
    return dict(incident_trials=denominator,slot_trials=sum(exposures),policies=totals,
                saved_unmatched_rate_ci=[round(v,6) for v in
                (unit*sum(paired)/sum(exposures),vals[49],vals[1949])])


if __name__=='__main__':
    dev = len(sys.argv)>1
    path = pathlib.Path(sys.argv[1]) if dev else pathlib.Path(__file__).with_name('events.json')
    data = json.loads(path.read_text())
    print(json.dumps(dict(channels=len(data),clipped=sum(r['clipped'] for r in data),
        outside=sum(r['outside'] for r in data), unit='per 1000 slots' if dev else 'per nominal day',
        clean=summarize(data,[None],not dev), outages=summarize(data,[0,7,14,21,28],not dev)),
        indent=2,sort_keys=True))
