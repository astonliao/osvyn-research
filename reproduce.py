"""Offline reproduction for Osvyn Research v1.0.0. MIT, see split-repair/LICENSE."""
from pathlib import Path
import json
import subprocess
import sys

HOME = Path(__file__).resolve().parent
PROJECTS = ('split-repair', 'retry-lab', 'revision-queue', 'alert-replay', 'scan-audit', 'contour-review')


def check(success, message):
    if not success:
        raise ValueError(message)


def inspect(name, data):
    if name == 'split-repair':
        m = data['moves']
        check(data['cases']==120 and m['exact'] <= m['best_heuristic'] and
              data['cases_losing_to_best']==0 and m['exact'] <= .75*m['fresh'], 'repair regression')
        return f"{m['exact']:,} moves vs {m['fresh']:,} reshuffled"
    if name == 'retry-lab':
        p = {k:v['overall'] for k,v in data['policies'].items()}
        check(p['receipt']==p['native'] and p['receipt']['duplicates']==0 and
              p['blind']['duplicates']>0 and p['payload']['false_success']>0, 'fault not reproduced')
        return f"{p['blind']['duplicates']} extra writes under blind retry"
    if name == 'revision-queue':
        scores = data['test']['scores']
        a,b = scores[data['model']], scores[data['baseline']]
        check(a['reviewed']==b['reviewed'] and a['caught']>b['caught'] and
              data['subgroup_delta']['false_positive']<-.10 and data['passed'] is False, 'subgroup failure lost')
        return f"{a['caught']} vs {b['caught']} revisions found, subgroup requirement FAILED"
    if name == 'alert-replay':
        p = data['outages']['policies']
        check(p['missing']['changed_events']==p['missing']['delayed']==0 and
              p['missing']['unmatched_rate']<p['runs']['unmatched_rate'], 'alert comparison drifted')
        return f"{p['missing']['detected']} incident trials detected by each rule"
    if name == 'scan-audit':
        n = data['original_expected']-data['original_actual']
        check(n==5261 and not data['primary_accepted'] and len(data['exploratory_only'])==7,
              'reference failure lost')
        return f"reference check FAILED by {n:,} marks"
    if name == 'contour-review':
        check(data['vs_uniform'][1]<0<data['vs_uniform'][2], 'uncertainty changed')
        return f"{data['captured'][0]} of {data['flags']} flags captured, advantage uncertain"
    raise ValueError('unknown project')


def main():
    if sys.version_info[:3] != (3,11,15):
        print('The pinned runtime is CPython 3.11.15. Results below use your local interpreter.')
    for name in PROJECTS:
        folder = HOME/name
        command = [sys.executable,'-I','-B']
        subprocess.run(command+['test.py'],cwd=folder,check=True,timeout=90)
        result = subprocess.check_output(command+['run.py'],cwd=folder,timeout=90)
        data = json.loads(result)
        expected = json.loads((folder/'results.json').read_text(encoding='utf-8'))
        check(data==expected, name+' result differs from the published record')
        print(f"{name} reproduced — {inspect(name,data)}",flush=True)
    print('All six experiments reproduced. Scientific claims are evaluated separately.')


if __name__=='__main__':
    main()
