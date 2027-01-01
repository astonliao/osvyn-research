"""Verify coverage, export small label-only probes, and inspect a converter's replies."""
from collections import Counter
from pathlib import Path
import json
import random
import sys
from audit import load, require
from inputs import PINS, HF, download, read

ROOT = Path(__file__).resolve().parent
SCALE = 1000000


def source():
    repo = "datasets/pcuenq/coco2017-instances"
    raw = download(HF + repo + "/resolve/" + PINS[repo] + "/instances_val2017.json",
                   "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f", 20000000)
    src = read(raw)
    rows = {im["id"]: set() for im in src["images"]}
    objects = {}
    for a in src["annotations"]:
        rows[a["image_id"]].add(str(a["category_id"]))
        objects[a["id"]] = (a["image_id"], a["category_id"])
    require(len(objects) == len(src["annotations"]) == 36781 and len(rows) == 5000, "source changed")
    return rows, objects


def counts(rows, chosen):
    return Counter(g for i in chosen for g in rows[i])


def greedy(rows, need, weighted):
    all_counts = counts(rows, rows)
    score = {g: (SCALE // f if weighted else 1) for g, f in all_counts.items()}
    remaining = {g: need for g in all_counts}
    pool = set(rows)
    answer = []
    while max(remaining.values()):
        def priority(i):
            return (-sum(score[g] for g in rows[i] if remaining[g]), i)
        k = min(pool, key=priority)
        answer.append(k)
        pool.remove(k)
        for g in rows[k]:
            remaining[g] = max(0, remaining[g] - 1)
    tally = counts(rows, answer)
    for k in reversed(answer[:]):
        if all(tally[g] > need for g in rows[k]):
            answer.remove(k)
            tally.subtract(rows[k])
    return answer


def bound(rows, weights, need):
    require(set(weights) == set(counts(rows, rows)) and
            all(type(v) is int and v >= 0 for v in weights.values()), "invalid prices")
    excess = sum(max(0, sum(weights[g] for g in row)-SCALE) for row in rows.values())
    return (need * sum(weights.values()) - excess + SCALE - 1) // SCALE


def probe(objects, chosen, classes):
    # Compact annotation IDs in, sparse category IDs out. Preserve image and instance IDs.
    to_index = {int(g): i for i, g in enumerate(sorted(classes, key=int))}
    pairs = sorted((i, a, k) for a, (i, k) in objects.items() if i in chosen)
    return ([[i, a, to_index[g]] for i, a, g in pairs], [list(p) for p in pairs])


def check(expected, observed):
    require(isinstance(observed, list) and all(isinstance(row, list) and len(row) == 3
            and all(type(v) is int for v in row) for row in observed), "invalid output records")
    images = {r[0] for r in expected}
    missing = images - {r[0] for r in observed}
    kept = [r for r in expected if r[0] not in missing]
    require(len(missing) <= 1 and len({r[2] for r in kept}) == 80, "lost coverage")
    require(sorted(observed) == sorted(kept), "annotation mismatch")
    return dict(verified=len(observed), missing=sorted(missing))


def design(rows, objects, chosen, classes):
    tally = counts(rows, chosen)
    lost = []
    _, expected = probe(objects, set(chosen), classes)
    bad = 0
    trials = 0
    for i in chosen:
        survivors = [r for r in expected if r[0] != i]
        active = {str(r[2]) for r in survivors}
        lost.append(80-len(active))
        if len(active) == 80:
            check(expected, survivors)
        for a in classes:
            for b in classes:
                if a != b:
                    trials += 1
                    # For fixed annotations, mapping a to b is invisible iff a is absent.
                    bad += a not in active
    return dict(images=len(chosen), annotations=len(expected), minimum=min(tally[g] for g in classes),
                worst_missing=max(lost), deletions_losing_coverage=sum(x > 0 for x in lost),
                uncovered_faults=bad, fault_opportunities=trials)


def experiment(rows, objects, witness):
    rng = random.Random(901)
    classes = sorted(counts(rows, rows), key=int)
    require(len(classes) == 80, "class count")
    result = {}
    for n in (1, 2):
        w = witness[str(n)]
        chosen = w["images"]
        require(all(type(i) is int and i in rows for i in chosen) and len(set(chosen)) == len(chosen),
                "invalid cover")
        lower = bound(rows, w["weight"], n)
        designs = dict(optimized=chosen, greedy=greedy(rows, n, False), weighted=greedy(rows, n, True))
        scores = {k: design(rows, objects, v, classes) for k, v in designs.items()}
        require(all(s["minimum"] >= n and s["images"] >= lower for s in scores.values()), "certificate failure")
        random_counts = []
        pool = sorted(rows)
        for _ in range(1000):
            tally = counts(rows, rng.sample(pool, len(chosen)))
            random_counts.append(sum(tally[k] >= n for k in classes))
        random_counts.sort()
        result[str(n)] = dict(verified_lower=lower, designs=scores, random_meeting_target=random_counts.count(80),
                              random_classes=[random_counts[i] for i in (24, 499, 974)])
    d = result["2"]["designs"]
    best = d["optimized"]
    # One specific conditional fault, undetectable by all selected records.
    chosen = set(witness["2"]["images"])
    missed = next(a for a, (i, k) in sorted(objects.items()) if i not in chosen)
    altered = objects.copy()
    i, k = altered[missed]
    altered[missed] = (i, 1 if k != 1 else 2)
    expected = probe(objects, chosen, classes)[1]
    require(objects[missed] != altered[missed], "no counterexample")
    check(expected, probe(altered, chosen, classes)[1])
    result["unseen_annotation"] = missed
    result["gates"] = dict(smaller=best["images"] < min(d[k]["images"] for k in ("greedy", "weighted")),
                           tight=best["images"] - result["2"]["verified_lower"] <= 2,
                           robust=best["uncovered_faults"] == best["deletions_losing_coverage"] == 0)
    return result


def main(args):
    rows, objects = source()
    witness = load(ROOT / "witness.json")
    if not args:
        result = experiment(rows, objects, witness)
        print(json.dumps(result, indent=2, sort_keys=True))
        require(result == load(ROOT / "coverage.json"), "coverage results changed")
        print("Coverage and integer bounds verified.")
        return
    selected = set(witness["2"]["images"])
    classes = counts(rows, rows)
    require(len(classes) == 80 and min(counts(rows, selected)[k] for k in classes) >= 2, "probe coverage")
    cases, expected = probe(objects, selected, classes)
    if args == ["--export"]:
        print(json.dumps(cases))
    elif args == ["--expected"]:
        print(json.dumps(expected))
    elif len(args) == 2 and args[0] == "--check":
        print(json.dumps(check(expected, load(args[1]))))
    else:
        raise ValueError("usage: cover.py [--export | --expected | --check converted.json]")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (ValueError, TypeError, KeyError, OSError) as exc:
        print("Hold. Invalid source or conversion.", file=sys.stderr)
        sys.exit(2)
