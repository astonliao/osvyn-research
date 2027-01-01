"""Keep the model, counted pixels and reference interpretation separate."""
from collections import Counter
import hashlib
import numpy as np
from source import require
import bounds


def matrices(truth, pred):
    require(pred.shape == truth.shape and np.all(pred < 4), "unaligned predictions")
    return np.stack([np.bincount(4*r[r != 255]+p[r != 255], minlength=16).reshape(4, 4)
                     for r, p in zip(truth, pred)])


def dice(x):
    denom = x.sum(axis=-2) + x.sum(axis=-1)
    return np.divide(2*x.diagonal(axis1=-1, axis2=-2), denom, out=np.full(denom.shape, np.nan),
                     where=denom > 0)


def value(x):
    return float(x) if np.isfinite(x) else None


def summary(ms):
    x = ms.sum(axis=0)
    scores = dice(x)
    return dict(confusion=x.tolist(), dice=[value(v) for v in scores],
                macro=value(np.nanmean(scores)) if x.sum() else None,
                accurate=int(np.trace(x)), pixels=int(x.sum()),
                empty=int((ms.sum(axis=(1, 2)) == 0).sum()))


def support(mask, preds):
    return dict(frames=len(mask), void=int((mask == 255).sum()),
                selected=int((mask != 255).sum()), classes=np.bincount(
                    mask[mask != 255], minlength=4).tolist(),
                models={a: summary(matrices(mask, y)) for a, y in preds.items()})


def resamples(keys):
    rng = np.random.default_rng(631)
    groups = sorted(set(keys))
    ids = np.array([groups.index(k) for k in keys])
    freq = np.zeros((2000, len(groups)), dtype=np.int16)
    for rover in sorted({g[0] for g in groups}):
        ix = np.array([j for j, g in enumerate(groups) if g[0] == rover])
        pick = rng.integers(0, len(ix), size=(len(freq), len(ix)))
        for j, h in enumerate(ix):
            freq[:, h] = (pick == j).sum(axis=1)
    return freq[:, ids]


def interval(pairs, keys):
    freq = resamples(keys)
    scores = []
    full = []
    for m in pairs:
        q = np.einsum("bi,ijk->bjk", freq, m)
        full.append(np.sum((q.sum(axis=-1) > 0).all(axis=-1)))
        scores.append(dice(q))
    valid = np.isfinite(scores[0]).all(axis=1) & np.isfinite(scores[1]).all(axis=1)
    dif = (scores[0][valid]-scores[1][valid]).mean(axis=1)
    return dict(groups=len(set(keys)), complete=int(valid.sum()),
                all_reference_classes=[int(x) for x in full],
                delta95=np.quantile(dif, [.025, .975]).tolist() if len(dif) else [None, None])


def shift(a, b, preds):
    on = (a != 255) & (b != 255)
    return dict(lost=int(((a != 255) & (b == 255)).sum()),
                new=int(((a == 255) & (b != 255)).sum()), changed=int((on & (a != b)).sum()),
                common=int(on.sum()), shared=[{k: summary(matrices(
                    np.where(on, lab, 255), pred))["macro"] for k, pred in preds.items()} for lab in (a, b)])


def review(rows, masks, raw, preds, control):
    names = ["local", control]
    mains = {k: preds[k] for k in names}
    analysis = [support(y, preds) for y in masks]
    current = analysis[1]
    def gain(s):
        x, y = [s["models"][k]["macro"] for k in names]
        return None if x is None or y is None else x-y
    by_rover = {}
    for code, name in [("1", "Opportunity"), ("2", "Spirit")]:
        ii = [i for i, r in enumerate(rows) if r[1][0] == code]
        by_rover[name] = support(masks[1][ii], {k: p[ii] for k, p in preds.items()})
    worst = min((v, rover, j) for rover, s in by_rover.items()
                for j, v in enumerate(s["models"]["local"]["dice"]) if v is not None)
    delta = [gain(s) for s in analysis]
    per_class = [None if a is None or b is None else a-b for a, b in zip(
        current["models"]["local"]["dice"], current["models"][control]["dice"])]
    paired = [matrices(masks[1], p) for p in mains.values()]
    uncertainty = {k: interval(paired, [(r[1][0], r[ix]) for r in rows])
                   for k, ix in (("sol", 3), ("motion", 2))}
    sol = uncertainty["sol"]
    constraints = dict(classes=min(current["classes"]) > 0, gain=delta[1] is not None and delta[1] >= .02,
                       interval=sol["complete"] == 2000 and sol["delta95"][0] > 0,
                       per_class=all(d is not None and d >= -.03 for d in per_class),
                       rover=all(gain(s) is not None and gain(s) >= -.03 for s in by_rover.values()),
                       same_sign=all(d is not None and d >= 0 for d in delta))
    differences = [shift(masks[a], masks[b], mains) for a, b in [(0, 1), (1, 2), (0, 2)]]
    variation = {}
    for k in ("global", "frame", "local"):
        v = [x["models"][k]["macro"] for x in analysis]
        variation[k] = None if None in v else v[-1]-v[0]
    present = raw != 255
    choice = bounds.allowed(raw, 4)
    single = (choice != 0) & ((choice & (choice-1)) == 0)
    counts = present.sum(axis=0)
    first = np.where(present, raw, 255).min(axis=0)
    match = []
    for j, target in enumerate(masks, 1):
        built = np.where(single & (counts >= j), first, 255)
        match.append(dict(different=int((built != target).sum()),
                          frames=int((built != target).any(axis=(1, 2)).sum()),
                          estimated_void_labelled=int(((built == 255) & (target != 255)).sum()),
                          estimated_label_void=int(((built != 255) & (target == 255)).sum()),
                          changed_class=int(((built != 255) & (target != 255) & (built != target)).sum())))
    plurality = np.stack([(raw == k).sum(axis=0) for k in range(4)])
    nominal = np.where(choice != 0, plurality.argmax(axis=0), 255).astype("u1")
    nominal_results = support(nominal, mains)
    envelope = bounds.audit(preds["local"], preds[control], raw, 4)
    for j, band in enumerate(envelope):
        a, b = (nominal_results["models"][k]["dice"][j] for k in names)
        band["nominal"] = None if a is None or b is None else a-b
        if band["nominal"] is not None:
            low, high = (point[0] for point in band["endpoints"])
            require(low-1e-12 <= a-b <= high+1e-12, "nominal outside band")
            band["reversal"] = bool(low < 0 < high and a != b)
    row_loss = np.array([np.trace(x) for x in paired[0]])-np.array([np.trace(x) for x in paired[1]])
    fail = int(row_loss.argmin())
    return dict(agreement=analysis, by_rover=by_rover, worst_rover_class=worst, gain=delta,
                control=control, per_class=per_class, interval=uncertainty, gates=constraints,
                transfer=all(constraints.values()), intersections=differences,
                fixed_model_shift=variation, shift_pass=any(abs(v) >= .03 for v in variation.values()
                                                           if v is not None),
                raw=dict(support=int((choice > 0).sum()), ambiguous=int(((choice != 0) & ~single).sum()),
                         reconstruction=match, plurality=nominal_results, paired=envelope),
                worst_count=dict(key=rows[fail][1], sol=rows[fail][3], correct_difference=int(row_loss[fail]),
                                 scores=[summary(x[fail:fail+1]) for x in paired]),
                prediction_hashes={k: hashlib.sha256(a.tobytes()).hexdigest() for k, a in preds.items()})
