"""Create the offline exercise with only rounded aggregates over groups of 32 or 33."""
import json
import math
from pathlib import Path


def render(test):
    rows = test["imports"]["aggregate_trillionths"]
    if len(rows)!=5 or any(len(r)!=6 or any(type(v)!=int or abs(v)>10**12 for v in r) for r in rows):
        raise ValueError("invalid display groups")
    values = {k:test["models"][k]["mean"] for k in ("flat","nested")}
    if not all(type(v)==float and math.isfinite(v) and 0<=v<=1 for v in values.values()):
        raise ValueError("invalid mean")
    template = Path(__file__).with_name("lab.template").read_text()
    return template.replace("__REPORT__",json.dumps(dict(rows=rows,**values),sort_keys=True))


if __name__=="__main__":
    import sys
    Path(sys.argv[2]).write_text(render(json.loads(Path(sys.argv[1]).read_text())))
