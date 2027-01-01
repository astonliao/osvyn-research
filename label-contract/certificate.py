"""Check integer lower bounds for multicover with no solver and no numerical tolerances."""
from audit import require, load
from cover import counts, ROOT


def prove(node, rows, classes, need, target, take=frozenset(), drop=frozenset()):
    require(type(node) is list, "malformed proof")
    if len(node) == 3:
        i, yes, no = node
        require(type(i) is int and i in rows and i not in take | drop, "invalid branch")
        return (prove(yes, rows, classes, need, target, take | {i}, drop) +
                prove(no, rows, classes, need, target, take, drop | {i}))
    require(len(node) == len(classes)+1 and all(type(v) is int and v >= 0 for v in node)
            and node[0] > 0, "invalid prices")
    unit = node[0]
    price = dict(zip(classes, node[1:]))
    # Cost minus demand value is bounded below by the costs of required images
    # net of their prices and any negative net costs on the remaining choices.
    lower = need * sum(price.values())
    for i, group in rows.items():
        if i not in drop:
            net = unit - sum(map(price.get, group))
            lower += net if i in take else min(0, net)
    require(lower > (target - 1) * unit, "lower bound too weak")
    return 1


def check(rows):
    images = load(ROOT / "witness.json")
    classes = sorted(counts(rows, rows), key=int)
    for n in (1, 2):
        chosen = images[str(n)]["images"]
        require(len(set(chosen)) == len(chosen) and all(i in rows for i in chosen), "invalid witness")
        tally = counts(rows, chosen)
        require(all(tally[k] >= n for k in classes), "incomplete coverage")
        tree = load(ROOT / ("tree" + str(n) + ".json"))
        leaves = prove(tree, rows, classes, n, len(chosen))
        print("Multiplicity", n, "minimum", len(chosen), "proved across", leaves, "leaves")
