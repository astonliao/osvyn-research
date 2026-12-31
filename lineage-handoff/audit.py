"""Independently reconstruct planned cases and call counts, without reading score code."""
import csv
import json
from pathlib import Path
import sys

FAMILIES = ('add_related','rename_other_item','move_outside','add_outside','remove_other_item',
            'revoke_outside','new_train_sibling','nested_validation','new_parent',
            'link_train_item','partial_revocation','missing_request')
MODES = ('indexed','scan','preflight','item','snapshot')
FAULTS = {'ok':(1,0),'before':(2,1),'after':(1,1),'twice':(2,2)}


def verify(folder):
    with (folder/'episodes.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    keys = set()
    for row in rows:
        i = int(row['task'])
        mode = row['mode']
        schedule = row['schedule']
        change = int(row['changed'])
        if not 0<=i<48 or row['family']!=FAMILIES[i//4] or change not in (0,1) or mode not in MODES:
            raise ValueError('Population')
        keys.add((i,change,mode,schedule))
        eligible = not change or i<24
        if int(row['eligible'])!=eligible:
            raise ValueError('Reference decision')
        attempts,reads = FAULTS[schedule]
        if row['status']=='blocked' and schedule in ('after','twice'):
            attempts += 1
        if [int(row[k]) for k in ('plans','attempts','lookups','calls')] != [1,attempts,reads,1+attempts+reads]:
            raise ValueError('Cost mismatch')
        if bool(int(row['complete'])) != (row['status']==('queued' if eligible else 'blocked')
                                          and not int(row['duplicate']) and not int(row['incorrect'])):
            raise ValueError('Receipt mismatch')
    if len(keys)!=1920 or len(rows)!=1920:
        raise ValueError('Incomplete replay')
    ref = json.loads((folder/'result.json').read_text())
    for mode in MODES:
        for flag,label in enumerate(['unchanged','changed']):
            subset = [r for r in rows if r['mode']==mode and int(r['changed'])==flag]
            for field,value in ref['results'][mode][label].items():
                total = len(subset) if field=='total' else sum(int(r[field]) for r in subset)
                if total!=value:
                    raise ValueError('Aggregate mismatch')
    print('Independent population, response, call and aggregate checks passed for 1,920 episodes')


if __name__=='__main__':
    verify(Path(sys.argv[1]))
