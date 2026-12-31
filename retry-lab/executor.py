"""A SQLite-backed event tool. All effects are local database records."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile

FIELDS = ('tenant', 'intent', 'tool', 'payload')
POLICIES = ('blind', 'stop', 'payload', 'native', 'receipt')


def setup(path):
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
          CREATE TABLE events (id INTEGER PRIMARY KEY, tenant TEXT NOT NULL,
            intent TEXT NOT NULL, tool TEXT NOT NULL, payload TEXT NOT NULL);
          CREATE TABLE receipts (tenant TEXT, request_key TEXT, event_id INTEGER NOT NULL,
            PRIMARY KEY (tenant, request_key), FOREIGN KEY (event_id) REFERENCES events(id));
        """)


def perform(path, request, policy, rollback=False):
    if (not isinstance(request, dict) or set(request) != set(FIELDS)
            or any(not isinstance(v, str) or not v.strip() for v in request.values())
            or policy not in POLICIES):
        raise ValueError('malformed request or policy')
    tenant, intent, tool, payload = args = tuple(request[k] for k in FIELDS)
    if policy == 'payload':
        key = json.dumps([tool, payload])
    elif policy in ('receipt', 'native'):
        key = intent
    else:
        key = None
    with closing(sqlite3.connect(path, timeout=5)) as db, db:
        db.execute('PRAGMA foreign_keys=ON')
        # Reserve the writer before testing for a receipt.
        db.execute('BEGIN IMMEDIATE')
        if key is not None:
            old = db.execute("""
                SELECT e.id,e.tenant,e.intent,e.tool,e.payload FROM receipts r
                JOIN events e ON e.id=r.event_id WHERE r.tenant=? AND r.request_key=?
            """, (tenant, key)).fetchone()
            if old:
                if policy == 'receipt' and old[1:] != args:
                    raise ValueError('intent reused with different content')
                return old[0]
        event = db.execute('INSERT INTO events VALUES (NULL,?,?,?,?)', args).lastrowid
        if rollback:
            raise RuntimeError('interrupted before receipt')
        if key is not None:
            db.execute('INSERT INTO receipts VALUES (?,?,?)', (tenant,key,event))
        return event


def audit(path, request):
    with closing(sqlite3.connect(path)) as db:
        return db.execute("""SELECT count(*) FROM events
            WHERE tenant=? AND intent=? AND tool=? AND payload=?""",
            tuple(request[k] for k in FIELDS)).fetchone()[0]


def execute(path, request, policy, schedule):
    elapsed = 0
    for call in range(1,4):
        fault = schedule[call-1] if call <= len(schedule) else 'ok'
        if fault not in ('before','after','ok'):
            raise ValueError('unknown fault')
        if fault != 'before':
            perform(path, request, policy)
        if fault == 'ok':
            return True, call, elapsed+12
        elapsed += 100
        if policy == 'stop':
            break
    return False, call, elapsed


if __name__ == '__main__':
    work = json.loads(Path(__file__).with_name('example.json').read_text())
    with tempfile.TemporaryDirectory() as d:
        for policy in POLICIES:
            path = Path(d)/policy
            setup(path)
            ack, calls, ms = execute(path, work, policy, ['after'])
            print(policy, 'ack', ack, 'events', audit(path, work), 'calls', calls, 'ms', ms)
