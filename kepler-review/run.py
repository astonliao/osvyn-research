"""Fresh-source end-to-end replay. All files stay in a new user-selected directory."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from importlib.metadata import version


def check_versions():
    for line in Path(__file__).with_name('requirements.txt').read_text().splitlines():
        package,pin = line.split('==')
        if version(package).split('+')[0]!=pin:
            raise ValueError('Version mismatch: '+package)


def main(folder):
    check_versions()
    root = Path(__file__).resolve().parent
    subprocess.run([sys.executable,'-B',str(root/'test.py')],check=True)
    subprocess.run([sys.executable,'-B',str(root/'test_lineage.py')],check=True)
    import train
    import lineage
    import csv
    import evaluate
    import review
    import development
    import report
    import audit
    import scores
    import activation
    out,cache = folder/'fit',folder/'curves'
    folder.mkdir(parents=True,exist_ok=False)
    train.train(cache,out)
    lineage.kepler(cache,folder/'original-split.csv')
    with (folder/'original-split.csv').open(newline='') as f:
        manifest = lineage.audit(csv.DictReader(f))
    if manifest['passed'] or manifest['shared']['train_test']!=851:
        raise RuntimeError('Unable to replicate source overlap through public manifest format')
    evaluate.lock(out)
    evaluate.final(cache,out)
    development.run(cache,out)
    queue = review.batch(out,cache,None,folder/'queue.csv')
    audit.replay(folder)
    report.render(folder)
    activation.check(folder)
    r = json.loads((out/'results.json').read_text())
    d = json.loads((out/'diagnostic.json').read_text())
    t = json.loads((out/'training.json').read_text())
    expected = json.loads((root/'reference.json').read_text())
    errors = []
    if scores.pack(out)!=json.loads((root/'outputs.json').read_text()):
        errors.append('network scores differ')
    if queue['reviewed']!=r['policies']['holm']['review']['n']:
        errors.append('replayed routing disagrees with evaluation')
    if t['archived']!=expected['inventory'] or r['test']!=expected['evaluation']['test']:
        errors.append('inputs changed')
    if r!=expected['evaluation']:
        errors.append('test metrics differ')
    if d!=expected['diagnostic']:
        errors.append('diagnostic metrics differ')
    if json.loads((out/'calibration.json').read_text())!=expected['calibration']:
        errors.append('calibration differs')
    print('Queue',queue,'Observation',r['gates'])
    print('See',out.resolve())
    if errors:
        raise SystemExit('Replay mismatch. Inspect numerical environment and inputs: '+', '.join(errors))
    print('Exact reference replay passed. The improvement hypothesis failed.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=Path('replay'))
    main(parser.parse_args().directory)
