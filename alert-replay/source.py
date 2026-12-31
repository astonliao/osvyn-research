"""Optional source audit. Retrieve public interval summaries only, never model weights."""
import ast
import collections
import csv
import io
import json
import subprocess
import sys

BASE = 'https://raw.githubusercontent.com/khundman/telemanom/2e6c5b6c3558e7835601519b7bdef37c649bdbdc/'


def fetch(file):
    buf = subprocess.check_output(['curl','-q','-fsSL','--max-time','30',
                                   '--max-filesize','80000',BASE+file])
    return list(csv.DictReader(io.StringIO(buf.decode())))


def prepare(mission):
    runs = fetch('results/2018-05-19_15.00.10.csv')
    labels = fetch('labeled_anomalies.csv')
    data = []
    for r in runs:
        if r['spacecraft'] != mission or (mission=='SMAP' and r['chan_id']=='P-2'):
            continue
        label, = [l for l in labels if l['spacecraft']==mission and l['chan_id']==r['chan_id']]
        length = int(r['num_test_values'])
        if length+260 != int(label['num_values']):
            raise ValueError('horizon mismatch')
        truth = ast.literal_eval(label['anomaly_sequences'])
        pred = ast.literal_eval(r['tp_sequences']) + ast.literal_eval(r['fp_sequences'])
        if truth!=ast.literal_eval(r['anomaly_sequences']) or len(pred)!=int(r['n_predicted_anoms']):
            raise ValueError('source mismatch')
        def clip(ranges):
            if not all(0<=a<=b<length+260 for a,b in ranges):
                raise ValueError('invalid range')
            return sorted([max(0,a-250),min(length-1,b-250)] for a,b in ranges
                          if b>=250 and a<length+250)
        refs = clip(truth)
        data.append(dict(n=length, truth=refs, predicted=clip(pred),
                         outside=len(truth)-len(refs),
                         clipped=sum(a<250<=b or a<length+250<=b for a,b in truth)))
    if len(data) != {'SMAP':53,'MSL':27}[mission]:
        raise ValueError('channel count changed')
    return sorted(data,key=lambda r:json.dumps(r,sort_keys=True))


if __name__=='__main__':
    print(json.dumps(prepare('MSL' if '--dev' in sys.argv else 'SMAP'),sort_keys=True))
