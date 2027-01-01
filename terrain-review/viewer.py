"""Local, self-contained inspection of the two rovers, selected without manual picking."""
import base64
import json
from pathlib import Path
import numpy as np


def build(dest, report, rows, images, masks, raw, preds):
    control = report["control"]
    a, b = preds["local"], preds[control]
    truth = masks[1]
    gap = np.sum(truth == a, axis=(1, 2)) - np.sum(truth == b, axis=(1, 2))
    disagreement = np.sum((raw.min(axis=0) != 255) &
                          (raw.min(axis=0) != np.where(raw < 4, raw, 0).max(axis=0)), axis=(1, 2))
    loss = np.sum((masks[0] != 255) & (masks[2] == 255), axis=(1, 2))
    cases = []
    def pack(x):
        return base64.b64encode(np.ascontiguousarray(x).tobytes()).decode()
    for r, name in [("1", "Opportunity"), ("2", "Spirit")]:
        keys = [j for j, row in enumerate(rows) if row[1][0] == r]
        for arr, why in [(-gap, "Largest loss"), (gap, "Largest gain"),
                         (disagreement, "Most disputed"), (loss, "Largest coverage loss")]:
            i = max(keys, key=lambda j: arr[j])
            cases.append(dict(rover=name, key=rows[i][1], day=rows[i][3], why=why,
                              channels=[pack(x[i]) for x in [images, *masks, a, b]]))
    models = [x["models"] for x in report["agreement"]]
    data = dict(control=control, cases=cases,
                stats=[[x[k]["macro"] for k in ("local", control)] for x in models])
    template = Path(__file__).with_name("inspect.html").read_text()
    dest.write_text(template.replace("/*PAYLOAD*/null", json.dumps(data).replace("<", "\\u003c")))
