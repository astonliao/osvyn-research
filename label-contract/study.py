"""Prespecified comparisons. Identity and plus-one imports are deliberate counterfactuals."""
from collections import Counter
from itertools import combinations
import random
import re
from audit import verify, translate, require, norm
from inputs import lung, objects, language


def bundle(task, left, right, truth, names, mapping):
    trust = dict(version="1", task=task, concepts=names, nodes=dict(source=left, destination=right),
                 routes={"transfer": ["source", "destination"]}, outputs={})
    stage = lambda v: dict(task=task, labels=v)
    trial = dict(version="1", nodes=dict(source=stage(truth[0]), destination=stage(truth[1])),
                 routes={"transfer": mapping}, outputs={})
    return trust, trial


def controls(spec, x):
    a, b = [x["nodes"][k]["labels"] for k in ("source", "destination")]
    ab = x["routes"]["transfer"]
    numeric = set(ab) == set(a) and set(ab.values()) == set(b) and len(a) == len(b)
    match = lambda f: numeric and all(f(a[i]) == f(b[j]) for i, j in ab.items())
    book = spec["nodes"]
    fixed = numeric and all(book["source"][i] == book["destination"][j] for i, j in ab.items())
    inverse = {v: k for k, v in book["destination"].items()}
    expected = {k: inverse[v] for k, v in book["source"].items()}
    all_fixed = (all(t["task"] == spec["task"] for t in x["nodes"].values())
                 and x["outputs"] == spec["outputs"] == {}
                 and set(spec["routes"]) == set(x["routes"])
                 and all(t == expected for t in x["routes"].values())
                 and all(norm(v) in [norm(s) for s in spec["concepts"][book[node][i]]]
                         for node, d in x["nodes"].items() for i, v in d["labels"].items()))
    try:
        decision = verify(spec, x)
        approved = decision["decision"] == "allow"
    except ValueError:
        approved = False
    return dict(numeric=numeric, exact=match(str), normalized=match(norm), fixed=fixed, all_fixed=all_fixed, graph=approved)


def medical():
    card, file, counts, port = lung()
    positive = "Is a nodule"
    negative = "Not a nodule"
    names = dict(present=[positive], absent=[negative, "Is not a nodule"])
    ids = {k: k for k in card}
    # Consistency hypothesis only. Neither publication is a trusted adjudication.
    hypothesis = {"0": "present", "1": "absent"}
    spec, trial = bundle("presence", hypothesis, hypothesis, (card, file), names, ids)
    result = controls(spec, trial)
    spec["outputs"]["binary"] = dict(node="destination", event="present")
    trial["outputs"]["binary"] = dict(task=port, column="1")
    errors = verify(spec, trial)["errors"]
    pos = lambda table: sum(counts[k] for k, v in table.items() if v == positive)
    return dict(description=card, dictionary=file, class_counts=counts, description_positive=pos(card),
                dictionary_positive=pos(file), conflicts=sum(counts[k] for k in card if
                (file[k] == positive) != (card[k] == positive)), identity=result, port=port,
                witnesses=errors, action="hold for publisher clarification")


def language_cases():
    tests = {}
    for task, model, src, dst, inverse, digest in language():
        record = tests[model] = dict(task=task, dataset=src, model=dst, digest=digest)
        if not dst or any(re.fullmatch(r"(class|label)[_ -]?\d+|\d+", norm(x)) for x in dst.values()):
            record.update(action="hold opaque", inverse_present=bool(inverse))
            continue
        if inverse and {v: int(k) for k, v in dst.items()} != inverse:
            record.update(action="hold inconsistent inverse")
            continue
        by_name = {norm(v): k for k, v in dst.items()}
        if {norm(v) for v in src.values()} != set(by_name) or len(src) != len(by_name) or len(src) != len(dst):
            record.update(action="hold vocabulary")
            continue
        rename = {i: by_name[norm(v)] for i, v in src.items()}
        canon = lambda table: {k: norm(v) for k, v in table.items()}
        spec, trial = bundle(task, canon(src), canon(dst), (src, dst), {norm(v): [v] for v in src.values()},
                             {i: i for i in src})
        record.update(identity=controls(spec, trial), map=rename, action="compare", changed=sum(
            i != j for i, j in rename.items()))
        trial["routes"]["transfer"] = rename
        record["aligned"] = controls(spec, trial)
    return tests


def error_profile(mapping, truth, sparse, images, pairs):
    index = {key: i for i, key in enumerate(images)}
    wrong = [0] * len(images)
    invalid = wrong.copy()
    total = wrong.copy()
    first = None
    for image_id, category in pairs:
        i = index[image_id]
        total[i] += 1
        src = truth[category]
        proposed = mapping[src]
        if proposed not in sparse:
            invalid[i] += 1
        elif proposed != category:
            wrong[i] += 1
            if not first:
                first = [src, category, sparse[category], proposed, sparse[proposed]]
    rng = random.Random(749)
    draws = []
    # Pair by image. Correct import has zero errors for every sampled row.
    for _ in range(2000):
        idx = rng.choices(range(len(total)), k=len(total))
        draws.append(sum(map(wrong.__getitem__, idx)) / sum(map(total.__getitem__, idx)))
    draws.sort()
    return dict(valid_but_wrong=sum(wrong), invalid=sum(invalid), correct=sum(total)-sum(wrong)-sum(invalid),
                images_with_silent_error=sum(v > 0 for v in wrong), images_empty=total.count(0),
                paired_silent_rate=[sum(wrong)/sum(total), draws[49], draws[1949]], first=first)


def object_cases():
    compact, sparse, oracle, images, pairs = objects()
    expected = {str(i): j for i, j in enumerate(sorted(oracle, key=int))}
    require(oracle == sparse, "independent object codebooks differ")
    by_name = {norm(v): k for k, v in sparse.items()}
    crosswalk = {k: by_name[norm(v)] for k, v in compact.items()}
    require(crosswalk == expected, "compact label translation differs from independent order")
    source = {i: oracle[j] for i, j in expected.items()}
    spec, trial = bundle("object", source, oracle, (compact, sparse), {v: [v] for v in oracle.values()}, crosswalk)
    rev = {j: i for i, j in expected.items()}
    translated = translate(verify(spec, trial), "transfer", [int(rev[k]) for _, k in pairs])
    require(translated == [int(k) for _, k in pairs], "round trip failed")
    out = dict(images=len(images), annotations=len(pairs))
    for key, mapping in [("identity", {i: i for i in compact}),
                         ("plus_one", {i: str(int(i)+1) for i in compact}), ("approved", crosswalk)]:
        trial["routes"]["transfer"] = mapping
        out[key] = dict(allow=controls(spec, trial),
                        impact=error_profile(mapping, rev, sparse, images, pairs))
    faults = {}
    escaped = Counter()
    for i, j in combinations(compact, 2):
        swapped = crosswalk.copy()
        swapped[i], swapped[j] = swapped[j], swapped[i]
        trial["routes"]["transfer"] = swapped
        escaped.update(controls(spec, trial))
    faults["swaps_allowed"] = dict(escaped)
    trial["routes"]["transfer"] = crosswalk
    trial["nodes"]["destination"]["task"] = "dominant-object"
    faults["task"] = controls(spec, trial)
    trial["nodes"]["destination"]["task"] = "object"
    trial["nodes"]["destination"]["labels"] = dict(sparse, **{"1": sparse["2"], "2": sparse["1"]})
    faults["dictionary"] = controls(spec, trial)
    trial["nodes"]["destination"]["labels"] = sparse
    spec["routes"]["backup"] = ["source", "destination"]
    trial["routes"]["backup"] = swapped
    faults["second"] = controls(spec, trial)
    trial["routes"]["backup"] = crosswalk
    trial["outputs"]["unlisted"] = {"task": "object", "column": "1"}
    faults["extra"] = controls(spec, trial)
    trial["outputs"].clear()
    # A task incorrectly asserted at both ends has no remaining observable discrepancy.
    spec["task"] = "dominant-object"
    for node in trial["nodes"].values():
        node["task"] = "dominant-object"
    out["common_mode_allowed"] = controls(spec, trial)
    out["faults"] = faults
    return out


def evaluate():
    a = medical()
    b = language_cases()
    c = object_cases()
    tests = [x for x in b.values() if x["action"] == "compare"]
    holds = {key: sum(not t["aligned"][key] for t in tests) + int(not c["approved"]["allow"][key])
             for key in c["approved"]["allow"]}
    f = c["faults"]
    gates = dict(numeric_error=any(t["changed"] and t["identity"]["numeric"] for t in tests),
                 detects=f["swaps_allowed"]["graph"] == 0 and not any(
                     f[k]["graph"] for k in ["task", "dictionary", "second", "extra"]),
                 accepts=holds["graph"] == 0, holds=holds["graph"] <= holds["normalized"],
                 counterexample=f["second"]["fixed"] and not f["second"]["graph"])
    return dict(auc23=a, language=b, coco=c, valid_transfers=len(tests)+1, holds=holds, gates=gates)
