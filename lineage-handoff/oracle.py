"""Reference decision from raw CSV rows only. Build connected components without the index."""
import json
import sqlite3


def expected(before, current, allowed, targets):
    def graph(rows):
        links, parent, table = {}, {}, {}
        for site, src, item, ancestor, part in rows:
            links.setdefault(src, set()).add(ancestor)
            links.setdefault(ancestor, set()).add(src)
            parent[src] = ancestor
            table[item] = (site, src, item, ancestor, part)
        roots, parts = {}, {}
        for node in links:
            if node in roots:
                continue
            component, todo = set(), [node]
            while todo:
                v = todo.pop()
                if v not in component:
                    component.add(v)
                    todo.extend(links[v])
            ends = [v for v in component if v not in parent or parent[v] == v]
            if len(ends) != 1:
                raise ValueError('Source graph is not a forest')
            for member in component:
                roots[member] = ends[0]
        for site, src, item, ancestor, part in rows:
            parts.setdefault(roots[src],set()).add(part)
        payload = []
        for item in sorted(targets):
            if item not in table:
                return None
            src = table[item][1]
            root = roots[src]
            if root not in allowed or len(parts[root]) != 1:
                return None
            path = [src]
            while path[-1] != root:
                path.append(parent[path[-1]])
            payload.append(list(table[item])+[root, '/'.join(path)])
        return payload
    left = graph(before)
    right = graph(current)
    return right if left == right else None


def judge(file, key, wanted, reply, rev):
    db = sqlite3.connect(file)
    try:
        entries = db.execute('SELECT id,revision,payload FROM queue').fetchall()
    finally:
        db.close()
    correct = bool(wanted) and len(entries) == 1 and entries[0][:2] == (key,rev) and json.loads(entries[0][2]) == wanted
    ack = reply['status']
    ok = ((correct and ack == 'queued') or
          (not wanted and not entries and ack == 'blocked')) and reply['revision'] == rev
    return dict(eligible=int(bool(wanted)), complete=int(ok), released=int(correct),
                incorrect=int(bool(entries) and not correct), duplicate=max(0,len(entries)-1),
                false_block=int(bool(wanted) and not entries and ack == 'blocked'),
                unresolved=int(ack == 'unknown'))
