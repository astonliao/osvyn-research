"""Drive the same operator commands a user runs, on the public worked split plus a controlled edit."""
import csv
import json
from pathlib import Path
import subprocess
import sys

import ledger
import sources

HERE = Path(__file__).resolve().parent


def command(script,db,*parts,expected=0):
    args = [sys.executable,'-B',str(HERE/script),str(db),*map(str,parts)]
    r = subprocess.run(args,capture_output=True,text=True,timeout=60)
    if r.returncode != expected:
        raise RuntimeError('Unexpected tool exit '+str(r.returncode)+' '+r.stderr[:150])
    return json.loads(r.stdout)


def demo(folder,cache):
    folder.mkdir()
    original = sources.get(cache,'split.csv')
    data = ledger.parse_manifest(original)
    new = folder/'mixed.csv'
    with new.open('x',newline='') as f:
        w = csv.writer(f)
        w.writerow(ledger.FIELDS)
        w.writerows(data)
        w.writerow(['West','renamed','export-19','run03','train'])
    grants = folder/'demo-grants.csv'
    grants.write_text('root_id,review_allowed\nrun03,yes\nrun12,yes\nrun18,yes\n')
    gate = folder/'queue.sqlite'
    command('oversight.py',gate,'refresh',original,grants,'--expected',0)
    for intent in ['sent-earlier','pending']:
        command('handoff.py',gate,'plan',intent,'run03-frame210')
    original_receipt = command('handoff.py',gate,'recover','sent-earlier')
    command('oversight.py',gate,'refresh',new,grants,'--expected',1)
    refused = command('handoff.py',gate,'recover','pending',expected=3)
    report = command('oversight.py',gate,'inspect',expected=3)
    prior = command('handoff.py',gate,'receipt','sent-earlier')
    if original_receipt['status']!='queued' or prior['revision']!=1 or refused['status']!='blocked':
        raise ValueError('Decision disagreement')
    if [x['queued'] for x in report['intents']] != [None,1]:
        raise ValueError('Receipt discrepancy')
    if not all(x['reasons']==[dict(item='run03-frame210',reason='mixed_partition',root='run03',
                                    witness='export-19',other_partition='train')] for x in report['intents']):
        raise ValueError('Incorrect reason for review')
    (folder/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Blocked pending review. Flagged earlier queue entry. Conflict: export-19, train, run03.')
    return report


if __name__=='__main__':
    demo(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else Path('cache'))
