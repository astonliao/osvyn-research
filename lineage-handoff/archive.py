"""Known-answer integration across two Osvyn studies. Never load a model or export example IDs."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import tempfile
import ledger

DIGEST = '9109301dd42eeae4c832493b6e122e0bb8efd8755bcc217cccb1f5b490995a32'


def check(rows, extra):
    test = [r for r in rows if r[4]=='test']
    late = [r for r in rows if r[4] in extra]
    bundles = defaultdict(list)
    for row in test:
        bundles[row[1]].append(row[2])
    conflicts = set(bundles).intersection(r[1] for r in late)
    if len(test)!=1574 or len(bundles)!=1499 or any(r[1]!=r[3] for r in rows):
        raise ValueError('Unexpected grouping')
    if extra==['train'] and len(conflicts)!=851:
        raise ValueError('Known overlap differs')
    modes = ['indexed','snapshot','item','preflight']
    stats = {}
    with tempfile.TemporaryDirectory() as directory:
        dbfile = Path(directory)/'study.sqlite'
        ledger.refresh(dbfile,test,list(bundles),0)
        # Each method gets an identical frozen plan under a separate task name.
        for source,items in bundles.items():
            for mode in modes:
                ledger.plan(dbfile,mode+'-'+source,items)
        all_rows = test+late
        ledger.refresh(dbfile,all_rows,sorted({r[1] for r in all_rows}),1)
        for mode in modes:
            with ledger.database(dbfile) as db:
                for source in bundles:
                    ledger.enqueue(db,mode+'-'+source,mode)
            with ledger.database(dbfile) as db:
                writes = list(db.execute('SELECT id,revision,payload FROM queue WHERE id LIKE ?',
                                         (mode+'-%',)))
                done = set()
                for intent,revision,raw in writes:
                    source = intent.split('-',1)[1]
                    if revision!=2 or [r[2] for r in json.loads(raw)]!=sorted(bundles[source]):
                        raise ValueError('Queue payload changed')
                    done.add(source)
                if len(done)!=len(writes):
                    raise ValueError('Duplicate release')
            stats[mode] = dict(queued=len(done),incorrect=len(done & conflicts),
                               false_block=len((set(bundles)-conflicts)-done))
    if stats['indexed']['incorrect'] or stats['indexed']['false_block']:
        raise ValueError('Known-overlap regression')
    return dict(added=extra, later_examples=len(late), requested=len(bundles),
                conflicts=len(conflicts), results=stats)


def run(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=DIGEST:
        raise ValueError('Use the exact Kepler export. No external inputs permitted for this check.')
    rows = ledger.parse_manifest(path)
    return [check(rows,['train']),check(rows,['train','validation'])]


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest',type=Path)
    args = p.parse_args()
    print(json.dumps(run(args.manifest),indent=2))
