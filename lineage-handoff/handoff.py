"""Coordinate local planning, enqueue and receipt tools. Only indexed checks are exposed by the CLI."""
import argparse
import json
import os
from pathlib import Path
import select
import sys
import threading
import time
import ledger


def _worker(file, request):
    """Each invocation runs in its own short-lived process. Fault hooks are benchmark-only."""
    call, key, args, policy, fault = json.loads(request)
    if call == 'plan':
        return ledger.plan(file, key, args)
    if call not in ('enqueue', 'receipt'):
        raise ValueError('Unknown tool')
    with ledger.database(file) as db:
        if call == 'receipt':
            return ledger.lookup(db, key)
        result = ledger.enqueue(db, key, policy)
        if fault == 'before':
            os._exit(77)  # exit our disposable tool with a real uncommitted transaction
    if fault == 'after':
        os._exit(77)
    if fault == 'late':
        time.sleep(.12)
    return result


def dispatch(file, call, key, args=(), *, policy='indexed', fault='none', timeout=10.0):
    """Bounded local JSON exchange. Drain late output and join the child, without sending signals."""
    if threading.active_count() != 1:
        raise RuntimeError('Run the CLI in a dedicated single-threaded POSIX process')
    if fault not in ('none','before','after','late') or timeout <= 0:
        raise ValueError('Invalid transport settings')
    request = json.dumps([call, key, args, policy, fault], separators=(',', ':'))
    start = time.monotonic_ns()
    reader, writer = os.pipe()
    pid = os.fork()
    if not pid:
        os.close(reader)
        try:
            out = _worker(file, request)
            os.write(writer, json.dumps(out).encode())
            os._exit(0)
        except Exception as exc:
            detail = str(exc)[:240] if isinstance(exc, ValueError) else type(exc).__name__
            os.write(writer, json.dumps(dict(error=detail)).encode())
            os._exit(2)
    os.close(writer)
    try:
        available = bool(select.select([reader], [], [], timeout)[0])
        raw = os.read(reader, 4096)
    finally:
        os.close(reader)
        _, code, cost = os.wait4(pid, 0)
    elapsed = time.monotonic_ns()-start
    if not os.WIFEXITED(code) or os.WEXITSTATUS(code) not in (0, 2, 77):
        raise RuntimeError('Unexpected worker exit. Reconcile the durable intent before retrying.')
    if os.WEXITSTATUS(code) == 2:
        raise ValueError(json.loads(raw)['error'])
    if not available or not raw:
        result = dict(status='unknown', revision=None, probes=None)
    else:
        result = json.loads(raw)
    return dict(**result, tool=call, wall_ns=elapsed,
                cpu_us=round((cost.ru_utime+cost.ru_stime)*1e6))


def recover(file, key, *, policy='indexed', faults=()):
    """The retry controller sees only replies. It never uses the fault type to decide what to do."""
    calls = []
    def issue(attempt):
        fault = faults[attempt] if attempt < len(faults) else 'none'
        return dispatch(file, 'enqueue', key, policy=policy, fault=fault)
    for i in range(3):
        reply = issue(i)
        calls.append(reply)
        if reply['status'] != 'unknown':
            break
        reply = dispatch(file, 'receipt', key)
        calls.append(reply)
        if reply['status'] == 'queued':
            break
    return dict(status=reply['status'], revision=reply['revision'], calls=calls)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('database', type=Path)
    sub = p.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('refresh', help='Load a complete CSV snapshot and explicit local grants')
    r.add_argument('manifest', type=Path)
    r.add_argument('grants', type=Path)
    r.add_argument('--expected', type=int, required=True)
    for name in ['plan','recover','receipt']:
        s = sub.add_parser(name)
        s.add_argument('intent')
        if name == 'plan':
            s.add_argument('items', nargs='+')
    args = p.parse_args()
    if args.cmd == 'refresh':
        n = ledger.refresh(args.database, ledger.parse_manifest(args.manifest),
                           ledger.parse_grants(args.grants), args.expected)
        output = dict(revision=n)
    elif args.cmd == 'recover':
        output = recover(args.database, args.intent)
    else:
        output = dispatch(args.database,args.cmd,args.intent,getattr(args,'items',[]))
    print(json.dumps(output,sort_keys=True))
    return 0 if output.get('status') not in ('unknown','blocked') else 3


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError, ledger.sqlite3.Error, ledger.csv.Error) as exc:
        print('Cannot process request:', str(exc) if isinstance(exc,ValueError) else type(exc).__name__,
              file=sys.stderr)
        sys.exit(2)
