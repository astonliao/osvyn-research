"""Audit a run end to end through the same CSV interface a new user would invoke."""
import csv
import json
from pathlib import Path
import tempfile
import numpy as np
import data
import route
import prioritize
import labels


def replay(folder):
    fit,cache = folder/'fit',folder/'curves'
    result = json.loads((fit/'results.json').read_text())
    with tempfile.TemporaryDirectory() as tmp:
        train,cal,query,output = (Path(tmp,k+'.csv') for k in ['train','cal','query','queue'])
        val = np.load(fit/'validation.npz',allow_pickle=False)
        test = np.load(fit/'test.npz',allow_pickle=False)
        original = {k for k,i in data.read(cache,'train',True)}
        block = {k for k,i in data.read(cache,'val',True)}|{k for k,i in data.read(cache,'test',True)}
        def training(stars):
            with train.open('w',newline='') as f:
                w = csv.writer(f)
                w.writerow(['group'])
                w.writerows((k,) for k in sorted(stars))
        with cal.open('w',newline='') as f:
            w = csv.writer(f)
            w.writerow(['group','event','score','label'])
            for (k,i),s,y in zip(val['ids'],val['p'].mean(0),val['labels']):
                w.writerow((k,i,s,int(y==2)))
        with query.open('w',newline='') as f:
            w = csv.writer(f)
            w.writerow(['group','event','score'])
            for (k,i),s in zip(test['ids'],test['p'].mean(0)):
                w.writerow((k,i,s))
        training(original)
        try:
            route.route(train,cal,query,output)
        except ValueError as e:
            if 'Shared source' not in str(e) or output.exists():
                raise
        else:
            raise RuntimeError('Failed to reject original training sources')
        training(original-block)
        receipt = route.route(train,cal,query,output)
        if receipt['review']!=result['policies']['holm']['review']['n']:
            raise RuntimeError('CSV review count mismatch')
        with open(folder/'queue.csv',newline='') as f:
            expected = {row['kepid']:row['review_rule'] for row in csv.DictReader(f)}
        with open(output,newline='') as f:
            actual = {row['group']:row['route'] for row in csv.DictReader(f)}
        if expected!=actual or len(actual)!=result['test']['stars']:
            raise RuntimeError('CSV routing mismatch')
        # Regenerate three rankings through a standalone, standard-library-only path.
        events,snr,q = zip(*labels.signals(folder))
        ids,_,orders = labels.orders(events,np.asarray(q),np.asarray(snr))
        exposed = prioritize.order(route.table(cal,True))
        for name,rank in exposed.items():
            if [str(k) for k in ids[orders[name]]]!=rank:
                raise ValueError('Ranking inconsistency: '+name)
        priorities = Path(tmp,'priorities.csv')
        prioritize.rank(cal,len(ids)//10,priorities)
        if len(priorities.read_text().splitlines())!=1+len(ids)//10:
            raise RuntimeError('Wrong budget')
        print('All three complete rankings agree on',len(ids),'calibration stars.')
        print('Original split refused. Clean routes agree on',len(actual),'stars.')


if __name__=='__main__':
    import sys
    replay(Path(sys.argv[1]))
