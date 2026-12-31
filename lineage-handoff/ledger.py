"""A local manifest authority. Its only effect is an ID-only entry in a review queue."""
import csv
import json
from contextlib import contextmanager
from pathlib import Path
import re
import sqlite3

FIELDS = ('site', 'recording_id', 'example_id', 'parent_recording_id', 'partition')
SPLITS = ('train', 'validation', 'test')
SCHEMA = """
CREATE TABLE IF NOT EXISTS epoch(current INTEGER NOT NULL);
INSERT INTO epoch SELECT 0 WHERE NOT EXISTS (SELECT 1 FROM epoch);
CREATE TABLE IF NOT EXISTS items(
  site TEXT, source TEXT, item TEXT PRIMARY KEY, parent TEXT,
  part TEXT, root TEXT, ancestry TEXT);
CREATE INDEX IF NOT EXISTS conflicts ON items(root,part);
CREATE TABLE IF NOT EXISTS grants(root TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS plans(
  id TEXT PRIMARY KEY, revision INTEGER NOT NULL, binding TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS queue(
  id TEXT PRIMARY KEY REFERENCES plans(id), revision INTEGER NOT NULL, payload TEXT NOT NULL);
"""


def token(x):
    if not isinstance(x, str) or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,126}', x):
        raise ValueError('IDs must be short unambiguous ASCII tokens')
    return x


def parse_manifest(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as src:
        reader = csv.reader(src, strict=True)
        if tuple(next(reader, [])) != FIELDS:
            raise ValueError('Unexpected split CSV schema')
        return [tuple(row) for row in reader]


def parse_grants(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as src:
        reader = csv.reader(src, strict=True)
        if next(reader, []) != ['root_id', 'review_allowed']:
            raise ValueError('Use root_id,review_allowed')
        result = {}
        for root, decision in reader:
            if token(root) in result or decision not in ('yes', 'no'):
                raise ValueError('Missing, conflicting or duplicate decisions')
            result[root] = decision == 'yes'
        return [k for k, ok in result.items() if ok]


def materialize(records):
    if not records:
        raise ValueError('Empty corpus')
    sites, parent, ids = {}, {}, set()
    for site, source, item, prev, part in records:
        for key in (site, source, item, prev):
            token(key)
        if item in ids or part not in SPLITS:
            raise ValueError('Duplicate example or bad partition')
        ids.add(item)
        for node in (source, prev):
            if sites.setdefault(node, site) != site:
                raise ValueError('Source crosses sites')
        if parent.setdefault(source, prev) != prev:
            raise ValueError('Conflicting source edges')
    output = []
    for site, source, item, prev, part in records:
        seq = [source]
        while parent.get(seq[-1], seq[-1]) != seq[-1]:
            node = parent[seq[-1]]
            if node in seq or len(seq) >= 64:
                raise ValueError('Cyclic or excessive ancestry')
            seq.append(node)
        output.append((site, source, item, prev, part, seq[-1], '/'.join(seq)))
    return output


@contextmanager
def database(file, create=False):
    path = Path(file).resolve()
    db = sqlite3.connect(path.as_uri() + ('?mode=rwc' if create else '?mode=rw'),
                         uri=True, isolation_level=None, timeout=5)
    try:
        db.execute('PRAGMA foreign_keys=ON')
        db.execute('PRAGMA synchronous=FULL')
        if create:
            db.executescript(SCHEMA)
        db.execute('BEGIN IMMEDIATE')
        yield db
        db.commit()
    finally:
        db.close()


def revision(db):
    return db.execute('SELECT current FROM epoch').fetchone()[0]


def refresh(file, rows, grants, expected):
    """Replace a complete manifest and its review grants atomically. No incremental edits."""
    compiled = materialize(rows)
    roots = {row[5] for row in compiled}
    allowed = [token(x) for x in grants]
    if len(set(allowed)) != len(allowed) or set(allowed) - roots:
        raise ValueError('Unknown or duplicate root permission')
    with database(file, create=expected == 0) as db:
        if expected != revision(db):
            raise ValueError('Snapshot revision mismatch')
        db.execute('DELETE FROM items')
        db.execute('DELETE FROM grants')
        db.executemany('INSERT INTO items VALUES(?,?,?,?,?,?,?)', compiled)
        db.executemany('INSERT INTO grants VALUES(?)', ((k,) for k in allowed))
        db.execute('UPDATE epoch SET current=current+1')
        return revision(db)


def observe(db, selection, mode='indexed'):
    """Return a stable binding or refuse the entire request. Call inside the write transaction."""
    visited = 0
    found = []
    if mode == 'scan':
        rows = list(db.execute('SELECT site,source,item,parent,part FROM items'))
        full = materialize(rows)
        current = {r[2]: r for r in full}
        visited = len(rows)
        found = [current.get(k) for k in selection]
    elif mode in ('indexed', 'item'):
        for k in selection:
            found.append(db.execute('SELECT * FROM items WHERE item=?', (k,)).fetchone())
            visited += 1
    else:
        raise ValueError('Invalid observation method')
    if not all(found):
        return None, visited
    for root, part in sorted({(r[5], r[4]) for r in found}):
        if not db.execute('SELECT 1 FROM grants WHERE root=?', (root,)).fetchone():
            return None, visited
        if mode == 'scan':
            if any(r[5] == root and r[4] != part for r in full):
                return None, visited
        elif mode == 'indexed':
            for other in SPLITS:
                if other == part:
                    continue
                # Count one logical record probe even on a negative lookup.
                visited += 1
                if db.execute('SELECT 1 FROM items WHERE root=? AND part=? LIMIT 1',
                              (root, other)).fetchone():
                    return None, visited
    return json.dumps(found, separators=(',', ':')), visited


def plan(file, intent, selection):
    token(intent)
    items = sorted(token(k) for k in selection)
    if not 1 <= len(items) <= 256 or len(set(items)) != len(items):
        raise ValueError('Select 1–256 distinct items')
    with database(file) as db:
        existing = db.execute('SELECT revision,binding FROM plans WHERE id=?', (intent,)).fetchone()
        if existing:
            if [r[2] for r in json.loads(existing[1])] != items:
                raise ValueError('Intent already bound to a different request')
            return dict(status='planned', revision=existing[0], probes=0)
        binding, probes = observe(db, items)
        if not binding:
            raise ValueError('Missing item, mixed root or missing grant')
        rev = revision(db)
        db.execute('INSERT INTO plans VALUES(?,?,?)', (intent, rev, binding))
        return dict(status='planned', revision=rev, probes=probes)


def lookup(db, intent):
    result = db.execute('SELECT revision FROM queue WHERE id=?', (token(intent),)).fetchone()
    return dict(status='queued' if result else 'unknown', revision=result[0] if result else None, probes=0)


def enqueue(db, intent, mode='indexed'):
    previous = lookup(db, intent)
    if previous['status'] == 'queued':
        return previous
    row = db.execute('SELECT revision,binding FROM plans WHERE id=?', (intent,)).fetchone()
    if not row:
        raise ValueError('Unknown intent')
    rev, binding = row
    now = revision(db)
    probes = 0
    if mode == 'preflight':
        accepted = True
    elif mode == 'snapshot':
        accepted = rev == now
    else:
        selection = [r[2] for r in json.loads(binding)]
        current, probes = observe(db, selection, mode)
        accepted = current == binding
    if accepted:
        db.execute('INSERT INTO queue VALUES(?,?,?)', (intent, now, binding))
    return dict(status='queued' if accepted else 'blocked', revision=now, probes=probes)
