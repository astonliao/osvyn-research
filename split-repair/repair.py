"""Exact minimum number of row changes under whole-source, exact-size constraints."""
import csv
import sys
from collections import defaultdict


def read(file):
    reader = csv.reader(file, strict=True)
    if next(reader, None) != ['id', 'source', 'split']:
        raise ValueError('expected id,source,split header')
    rows, seen = [], set()
    for row in reader:
        if (len(row) != 3 or any(not s or s.strip() != s or not s.isprintable() for s in row)
                or row[0] in seen or row[2] not in ('train', 'test')):
            raise ValueError(f'invalid or duplicate row at line {reader.line_num}')
        seen.add(row[0])
        rows.append(row)
    if not rows:
        raise ValueError('empty input')
    return rows


def repair(rows, method='exact', seed=0, limit=500_000):
    by = defaultdict(list)
    for i, (source, v) in enumerate(rows):
        if not source or type(v) is not bool:
            raise ValueError('expected a source and boolean')
        by[source].append(i)
    goal = sum(v for _, v in rows)
    if not rows:
        raise ValueError('empty input')
    groups, singles = [], []
    for source, ix in sorted(by.items()):
        t = sum(rows[i][1] for i in ix)
        if len(ix) == 1:
            singles.append((t, source))
        else:
            groups.append((len(ix), t, source))
    single_test = sum(t for t, _ in singles)
    singles.sort(key=lambda p: -p[0])
    if len(rows) > limit:
        raise ValueError('input exceeds budget')
    if method == 'exact':
        # For each possible test size keep the cheapest prefix and a bit path.
        dp = {0: (0, 0)}
        left = limit
        for n, t, source in groups:
            left -= 2 * len(dp)
            if left < 0:
                raise ValueError('transition budget exceeded')
            nxt = {}
            for used, (cost, bits) in dp.items():
                for size, delta, bit in [(used, t, 0), (used+n, n-t, 1)]:
                    item = (cost + delta, bits * 2 + bit)
                    if size <= goal and (size not in nxt or item < nxt[size]):
                        nxt[size] = item
            dp = nxt
        # Singletons can realize any residual count at exactly this cost.
        choices = [(cost + abs(goal-used-single_test), bits, used)
                   for used, (cost, bits) in dp.items() if goal-used <= len(singles)]
        if not choices:
            raise ValueError('no feasible whole-source assignment')
        _, bits, used = min(choices)
        chosen = {g for i, (_, _, g) in enumerate(reversed(groups)) if bits >> i & 1}
    else:
        import random
        chosen, used = set(), 0
        if method == 'fresh':
            rng = random.Random(seed + 1000)
            order = [(n, g) for n, t, g in groups] + [(1, g) for t, g in singles]
            rng.shuffle(order)
            for n, g in order:
                if used + n <= goal:
                    chosen.add(g)
                    used += n
            if used != goal:
                raise ValueError('fresh assignment failed')
            return [k in chosen for k, _ in rows]
        if method not in ('majority', 'greedy'):
            raise ValueError('unknown method')
        for n, t, g in sorted(groups, key=lambda x: -x[1]/x[0]):
            if 2*t > n or (method == 'greedy' and 2*t == n and used + n <= goal-single_test):
                chosen.add(g)
                used += n
        if not 0 <= goal-used <= len(singles):
            raise ValueError('cannot balance with singletons')
    chosen.update(g for _, g in singles[:goal-used])
    return [k in chosen for k, _ in rows]


if __name__ == '__main__':
    try:
        data = read(sys.stdin)
        result = repair([(src, split == 'test') for _, src, split in data])
        out = csv.writer(sys.stdout, lineterminator='\n')
        out.writerow(('id', 'source', 'split'))
        for (rid, src, _), v in zip(data, result):
            out.writerow((rid, src, 'test' if v else 'train'))
    except (ValueError, csv.Error) as e:
        sys.exit(str(e))
