"""Supplementary checks before a refresh and after a handoff. Never send or remove a file."""
import argparse
import csv
import json
from pathlib import Path
import sys
import ledger


def checked_refresh(file, rows, grants, expected, removals=()):
    """Fail closed on an unaccounted-for disappearance. Recheck the revision on write."""
    previous = set()
    if expected:
        with ledger.database(file) as db:
            if ledger.revision(db) != expected:
                raise ValueError('Stale update')
            previous = {item for item, in db.execute('SELECT item FROM items')}
    missing = previous - {r[2] for r in rows}
    acknowledged = {ledger.token(x) for x in removals}
    if missing != acknowledged:
        raise ValueError('Check complete snapshot and supply precisely the retired example IDs')
    return ledger.refresh(file, rows, grants, expected)


def inspect(file):
    """Revisit both pending and past intents. A flag does not undo a completed handoff."""
    with ledger.database(file) as db:
        result = []
        now = ledger.revision(db)
        for key, planned, raw, when in db.execute(
                'SELECT p.id,p.revision,p.binding,q.revision FROM plans p '
                'LEFT JOIN queue q ON p.id=q.id ORDER BY p.id'):
            reasons = []
            for site,src,item,parent,part,root,path in json.loads(raw):
                found = db.execute('SELECT * FROM items WHERE item=?',(item,)).fetchone()
                if not found:
                    reasons.append(dict(item=item, reason='missing_example'))
                elif found != (site,src,item,parent,part,root,path):
                    reasons.append(dict(item=item, reason='identity_or_split_changed'))
                if not db.execute('SELECT 1 FROM grants WHERE root=?',(root,)).fetchone():
                    reasons.append(dict(item=item, reason='no_review_grant', root=root))
                witness = db.execute('SELECT item,part FROM items WHERE root=? AND part<>? '
                                     'ORDER BY item LIMIT 1',(root,part)).fetchone()
                if witness:
                    reasons.append(dict(item=item,reason='mixed_partition',root=root,
                                        witness=witness[0],other_partition=witness[1]))
            result.append(dict(intent=key, planned=planned, queued=when,
                               follow_up=bool(reasons), reasons=reasons))
    return dict(snapshot=now, intents=result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('database',type=Path)
    sub = p.add_subparsers(dest='cmd',required=True)
    sub.add_parser('inspect')
    r = sub.add_parser('refresh')
    r.add_argument('manifest',type=Path)
    r.add_argument('grants',type=Path)
    r.add_argument('--expected',type=int,required=True)
    r.add_argument('--retired',type=Path,help='Reviewed list of retired example IDs, one per line')
    a = p.parse_args()
    if a.cmd == 'refresh':
        removed = a.retired.read_text(encoding='utf-8').splitlines() if a.retired else []
        rev = checked_refresh(a.database,ledger.parse_manifest(a.manifest),
                              ledger.parse_grants(a.grants),a.expected,removed)
        print(json.dumps(dict(revision=rev)))
        return 0
    result = inspect(a.database)
    print(json.dumps(result,indent=2))
    return 3 if any(x['follow_up'] for x in result['intents']) else 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError, ledger.sqlite3.Error, csv.Error) as exc:
        print('Cannot process snapshot:',str(exc) if isinstance(exc,ValueError) else type(exc).__name__,
              file=sys.stderr)
        sys.exit(2)
