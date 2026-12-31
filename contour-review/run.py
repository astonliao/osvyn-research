"""Measure review yield without revealing the original record order."""
from pathlib import Path
import sys
import json
import random
from statistics import mean


def measure(rows):
    n = len(rows)
    k = n//4
    flags = sum(left[2]>=.10 for right,left in rows)
    if not flags:
        return None
    # Source rows were independently shuffled before annotation metrics were read.
    by_gap = sorted(rows,key=lambda r:-r[0][2])
    by_dice = sorted(rows,key=lambda r:r[0][0])
    hits = [sum(left[2]>=.10 for right,left in order[:k]) for order in (by_gap,by_dice)]
    return dict(budget=k,flags=flags,captured=hits,
                paired=[hits[0]/flags-k/n,(hits[0]-hits[1])/flags],
                false_reviews=[k-h for h in hits],missed=[flags-h for h in hits],
                worst_missed=max((left[2] for right,left in by_gap[k:] if left[2]>=.10),default=None))


def evaluate(data):
    rows = data["pairs"]
    if data["empty"]:
        raise ValueError("empty mask in ratio analysis")
    n = len(rows)
    if not all(len(pair)==2 and all(len(eye)==3 and
             0<=eye[0]<=1 and 0<=eye[1]<=1 and 0<=eye[2] for eye in pair) for pair in rows):
        raise ValueError('invalid agreement profile')
    result = measure(rows)
    if result is None:
        raise ValueError('no review flags')
    means = {side:[round(mean(pair[i][j] for pair in rows),6) for j in range(3)]
             for i,side in enumerate(('right','left'))}
    rng = random.Random(617)
    draws = [measure(rng.choices(rows,k=n)) for _ in range(2000)]
    ok = [r for r in draws if r is not None]
    for j,key in enumerate(['vs_uniform','vs_dice']):
        arr = sorted(x['paired'][j] for x in ok)
        result[key] = [round(v,6) for v in (result['paired'][j],arr[int(.025*len(arr))],
                                            arr[int(.975*len(arr))-1])]
    del result['paired']
    return dict(result,patients=n,eyes=2*n,means=means,empty=data["empty"],zero_flag_draws=len(draws)-len(ok))


if __name__=='__main__':
    file = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('agreement.json')
    print(json.dumps(evaluate(json.loads(file.read_text())),sort_keys=True,indent=2))
