"""Optional one-core optimizer. The normal replay verifies a supplied certificate instead."""
import json
import sys
import highspy
from inputs import objects


def solve(rows, need):
    ids = sorted(rows)
    groups = sorted(set().union(*rows.values()), key=int)
    h = highspy.Highs()
    for k, v in [("threads", 1), ("output_flag", False), ("random_seed", 317),
                 ("mip_rel_gap", 0.0), ("time_limit", 28.0)]:
        if h.setOptionValue(k, v) != highspy.HighsStatus.kOk:
            raise RuntimeError(k)
    image = {i: h.addVariable(lb=0, ub=1, obj=1) for i in ids}
    for g in groups:
        h.addConstr(h.qsum(image[i] for i in ids if g in rows[i]) >= need)
    h.run()
    lp = h.getSolution()
    if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        raise RuntimeError("incomplete LP")
    weights = {g: max(0, round(w * 1000000)) for g, w in zip(groups, lp.row_dual)}
    for i in ids:
        h.changeColIntegrality(image[i], highspy.HighsVarType.kInteger)
    h.run()
    m = h.getSolution()
    if not m.value_valid:
        raise RuntimeError("no feasible witness")
    chosen = [i for i, v in zip(ids, m.col_value) if v > .5]
    penalty = sum(max(0, sum(weights[g] for g in groups_i) - 1000000) for groups_i in rows.values())
    print(need, h.getModelStatus(), "images", len(chosen),
          "dual cost", (need * sum(weights.values()) - penalty) / 1000000, file=sys.stderr)
    return dict(images=chosen, weight=weights)


if __name__ == "__main__":
    _, _, _, images, instances = objects()
    rows = {i: set() for i in images}
    for key, value in instances:
        rows[key].add(value)
    print(json.dumps({str(n): solve(rows, n) for n in (1, 2)}, indent=2, sort_keys=True))
