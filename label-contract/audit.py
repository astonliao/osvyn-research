"""Check a proposed label handoff against a separate, reviewed task definition."""
import argparse
import json
import re
import sys
from pathlib import Path


def unique(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError("duplicate JSON key")
        out[k] = v
    return out


def load(path):
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f, object_pairs_hook=unique)


def require(test, msg):
    if not test:
        raise ValueError(msg)


def text(x):
    require(isinstance(x, str) and x.strip(), "expected text")
    return x


def norm(x):
    return " ".join(text(x).casefold().split())


def code(x):
    require(isinstance(x, str) and re.fullmatch("0|[1-9][0-9]{0,9}", x), "noncanonical class ID")
    return x


def fields(o, names):
    require(type(o) is dict and set(o) == set(names.split()), "missing or unknown fields")


def dictionary(obj):
    require(type(obj) is dict and 2 <= len(obj) <= 10000, "invalid classes")
    return {code(k): text(v) for k, v in obj.items()}


def verify(trust, trial):
    fields(trust, "version task concepts nodes routes outputs")
    fields(trial, "version nodes routes outputs")
    require(trust["version"] == trial["version"] == "1", "unknown version")
    task = text(trust["task"])
    aliases = {}
    for key, terms in trust["concepts"].items():
        text(key)
        require(isinstance(terms, list) and terms, "empty aliases")
        for term in terms:
            name = norm(term)
            require(name not in aliases and not re.fullmatch(r"(?:label|class)[_ -]?\d+|\d+", name),
                    "ambiguous or opaque aliases")
            aliases[name] = key
    errors = []
    usable = {}
    refs = trust["nodes"]
    require(type(refs) is dict and len(refs) >= 2, "need two codebooks")
    require(set(refs) == set(trial["nodes"]), "node coverage")
    for name, table in refs.items():
        text(name)
        ref = dictionary(table)
        require(len(ref) == len(trust["concepts"]) and set(ref.values()) == set(trust["concepts"]),
                "trusted codes must be a bijection")
        observed = trial["nodes"][name]
        fields(observed, "task labels")
        if text(observed["task"]) != task:
            errors.append(["task", name])
        labels = dictionary(observed["labels"])
        require(set(labels) == set(ref), "incomplete or extra labels")
        for i, actual in labels.items():
            resolved = aliases.get(norm(actual))
            if resolved is None:
                errors.append(["unknown", name, i])
            elif resolved != ref[i]:
                errors.append(["meaning", name, i, ref[i], resolved])
    require(isinstance(trust["routes"], dict) and trust["routes"], "missing routes")
    require(set(trust["routes"]) == set(trial["routes"]), "route coverage")
    reach = {k: {k} for k in refs}
    for name, edge in trust["routes"].items():
        require(type(edge) is list and len(edge) == 2, "invalid route")
        a, b = edge
        require(a in refs and b in refs and a != b, "invalid endpoint")
        reach[a].add(b)
        reach[b].add(a)
        route = {k: code(v) for k, v in dictionary(trial["routes"][name]).items()}
        require(set(route) == set(refs[a]) and set(route.values()) == set(refs[b]), "incomplete translation")
        for i, j in route.items():
            if refs[a][i] != refs[b][j]:
                errors.append(["translation", name, i, j, refs[a][i], refs[b][j]])
        usable[name] = route
    seen = set()
    stack = [next(iter(refs))]
    while stack:
        x = stack.pop()
        if x not in seen:
            seen.add(x)
            stack.extend(reach[x] - seen)
    require(seen == set(refs), "disconnected graph")
    require(type(trust["outputs"]) is dict and set(trust["outputs"]) == set(trial["outputs"]),
            "output coverage")
    for name, port in trust["outputs"].items():
        fields(port, "node event")
        n = port["node"]
        require(n in refs and port["event"] in trust["concepts"], "invalid port")
        actual = trial["outputs"][name]
        fields(actual, "task column")
        j = code(actual["column"])
        if text(actual["task"]) != task or refs[n].get(j) != port["event"]:
            errors.append(["output", name, n, j])
    return {"decision": "hold" if errors else "allow", "errors": errors,
            "routes": {} if errors else usable}


def translate(result, route, values):
    require(result["decision"] == "allow" and route in result["routes"], "unapproved route")
    table = result["routes"][route]
    require(type(values) is list and all(type(v) is int and str(v) in table for v in values),
            "unknown or malformed input class")
    return [int(table[str(v)]) for v in values]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trust")
    ap.add_argument("trial")
    ap.add_argument("--translate", nargs=2, metavar=("ROUTE", "IDS_JSON"))
    args = ap.parse_args()
    try:
        result = verify(load(args.trust), load(args.trial))
        if args.translate and result["decision"] == "allow":
            result["translated"] = translate(result, args.translate[0], load(args.translate[1]))
    except (ValueError, KeyError, TypeError, AttributeError, OSError, RecursionError):
        result = {"decision": "hold", "errors": [["invalid input or incomplete contract"]], "routes": {}}
    print(json.dumps(result, sort_keys=True))
    return 0 if result["decision"] == "allow" else 2


if __name__ == "__main__":
    sys.exit(main())
