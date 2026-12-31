"""Check the published TFRecord split before training. Read source identifiers only."""
from pathlib import Path
from collections import Counter
import argparse
import json
import data


def inspect(streams):
    stars = {}
    keys = set()
    for name,stream in streams.items():
        stars[name] = Counter()
        for k,e in stream:
            if (k,e) in keys:
                raise ValueError('Repeated event ID')
            keys.add((k,e))
            stars[name][k] += 1
    if not all(stars.values()):
        raise ValueError('Empty partition')
    overlap = {}
    for a,b in [('train','val'),('train','test'),('val','test')]:
        shared = stars[a].keys() & stars[b].keys()
        overlap[a+'_'+b] = [len(shared),sum(stars[b][k] for k in shared)]
    return dict(rows={s:sum(r.values()) for s,r in stars.items()},
                stars={s:len(r) for s,r in stars.items()},overlap=overlap)


def main(cache):
    cache.mkdir(parents=True,exist_ok=True)
    splits = ['train','val','test']
    stats = inspect({k:data.read(cache,k,True) for k in splits})
    print(json.dumps(stats,indent=2))
    if any(n for n,_ in stats['overlap'].values()):
        raise SystemExit('Source overlap. Do not claim unseen stars with this partition.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    main(parser.parse_args().cache)
