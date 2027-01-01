"""Separate fitting from the held-out comparison, on disk and in the data reader."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import source
from source import require
import measure


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def read(path):
    return json.loads(path.read_text())


def stack(data, index, key):
    return np.stack([data[i][key] for i in index])


def weights_lock(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.glob("*.npz")) + [folder/"development.json"]}


def develop(cache, folder):
    require(not folder.exists(), "use a fresh fit directory")
    rows, data = source.arrays(cache, {"train", "dev"})
    fit = sorted(i for i in data if rows[i][0] == "train")
    dev = sorted(i for i in data if rows[i][0] == "dev")
    require(len(fit) == 384 and len(dev) == 96 and set(data) == set(fit+dev), "train contamination")
    require(set(rows[i][2] for i in fit).isdisjoint(rows[i][2] for i in dev), "site overlap")
    require(max(rows[i][3] for i in fit)+1000000 < min(rows[i][3] for i in dev), "time")
    folder.mkdir()
    import network
    report = network.train(folder, stack(data, fit, 0), stack(data, fit, 1))
    pred = network.predictions(folder, report, stack(data, dev, 0))
    report["dev"] = measure.support(stack(data, dev, 1), pred)
    report["control"] = max(("global", "frame"), key=lambda k: report["dev"]["models"][k]["macro"])
    write(folder/"development.json", report)
    write(folder/"lock.json", weights_lock(folder))
    print("Development lock generated", report["control"], flush=True)


def evaluate(cache, folder):
    require(weights_lock(folder) == read(folder/"lock.json"), "changed fit")
    require(not (folder/"test.json").exists(), "use an unused output folder")
    report = read(folder/"development.json")
    rows, data = source.arrays(cache, {"test"})
    ii = sorted(data)
    require(len(ii) == 204 and all(rows[i][0] == "test" for i in ii), "test contamination")
    require(all(set(data[i]) == set(range(len(data[i]))) for i in ii), "incomplete rows")
    images = stack(data, ii, 0)
    masks = [stack(data, ii, j) for j in (1, 2, 3)]
    raw = np.full((4, *images.shape), 255, dtype="u1")
    for k, i in enumerate(ii):
        for j in range(4, len(data[i])):
            raw[j-4, k] = data[i][j]
    import network
    network.setup()
    pred = network.predictions(folder, report, images)
    result = measure.review([rows[i] for i in ii], masks, raw, pred, report["control"])
    write(folder/"test.json", result)
    print("Reserved evaluation", result["transfer"], result["control"], result["gain"], flush=True)


def environment():
    import importlib.metadata as md
    for req in (source.ROOT / "requirements.txt").read_text().splitlines():
        pkg, version = req.split("==")
        require(md.version(pkg) == version, "version mismatch " + pkg)
    print("Pinned packages verified", sys.version.split()[0])


if __name__ == "__main__":
    phase, cache, out = sys.argv[1:]
    environment()
    {"develop": develop, "evaluate": evaluate}[phase](Path(cache), Path(out))
