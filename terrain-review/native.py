"""Post hoc native-resolution reconstruction without changing the primary evaluation."""
from collections import Counter
import io
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import source
from source import require
import measure
import pipeline


def reconstruct(votes, threshold):
    require(votes.dtype == np.uint8 and np.all((votes < 4) | (votes == 255)), "invalid vote")
    observed = votes < 4
    total = observed.sum(axis=0)
    lo = votes.min(axis=0)
    hi = np.where(observed, votes, 0).max(axis=0)
    clean = np.where((lo == hi) & (total >= threshold), lo, 255).astype("u1")
    return clean


def vote_only(votes):
    if len(votes) < 3:
        return np.full(votes.shape[1:], 255, dtype="u1")
    if len(votes) == 3:
        return np.where((votes[0] == votes[1]) & (votes[1] == votes[2]), votes[0], 255).astype("u1")
    require(len(votes) == 4, "alternative threshold assumes at most four votes")
    result = np.full(votes.shape[1:], 255, dtype="u1")
    for k in range(4):
        result[(votes == k).sum(axis=0) >= 3] = k
    return result


def full(data):
    with Image.open(io.BytesIO(data)) as img:
        x = np.asarray(img)
        if x.ndim == 3:
            require(np.all(x == x[..., :1]), "unexpected color")
            x = x[..., 0]
        require(x.shape == (1024, 1024) and x.dtype == np.uint8 and
                np.all((x < 4) | (x == 255)), "native layout")
        return x.copy()


def run(cache, fit):
    rows, decoded = source.arrays(cache, {"test"})
    _, _, requests = source.members(source.index(cache))
    selected = [x for x in requests if x[1] in decoded and x[2] != 0]
    blobs = {}
    for lo, hi, batch in source.batches(selected):
        block = source.fetch(lo, hi)
        for member, i, j in batch:
            data = source.read(member, block, lo)
            require(np.array_equal(source.pixels(data, False), decoded[i][j]), "sample mismatch")
            blobs[i, j] = data
    require(len(blobs) == 1171, "incomplete labels")
    errors = []
    all_counts = Counter()
    strict = []
    for i in sorted(decoded):
        source_masks = [full(blobs[i, j]) for j in range(1, 4)]
        votes = np.stack([full(blobs[i, j]) for j in range(4, len(decoded[i]))])
        stats = dict(more_than_two=int(((source_masks[2] < 4) & (source_masks[1] == 255)).sum()),
                     more_than_one=int(((source_masks[2] < 4) & (source_masks[0] == 255)).sum()),
                     alternative_min3=int((vote_only(votes) != source_masks[2]).sum()))
        for m in [1, 2, 3]:
            expected = reconstruct(votes, m)
            stats["min"+str(m)] = int((expected != source_masks[m-1]).sum())
        mask = Image.fromarray(expected).resize((source.SIDE, source.SIDE), Image.Resampling.NEAREST)
        strict.append(np.asarray(mask))
        if stats["min1"] + stats["min2"] + stats["min3"] + stats["alternative_min3"]:
            errors.append(dict(key=rows[i][1], files=len(votes), counts=stats))
        all_counts.update(stats)
    import network
    network.setup()
    ids = sorted(decoded)
    training = pipeline.read(fit/"development.json")
    pred = network.predictions(fit, training, pipeline.stack(decoded, ids, 0))
    a, b = "local", training["control"]
    check = np.stack(strict)
    original = pipeline.stack(decoded, ids, 3)
    before = measure.support(original, {a: pred[a], b: pred[b]})
    after = measure.support(check, {a: pred[a], b: pred[b]})
    require(all(before["models"][k] == pipeline.read(fit/"test.json")["agreement"][2]["models"][k]
                for k in (a, b)), "original score mismatch")
    return dict(files=len(blobs), frames=len(ids), pixels=len(ids)*1024**2, totals=dict(all_counts),
                mismatches=errors, changed_sample=int((check != original).sum()),
                added_sample=int(((check != 255) & (original == 255)).sum()),
                strict_reconstruction={k: after["models"][k]["macro"] for k in (a, b)},
                original={k: before["models"][k]["macro"] for k in (a, b)})


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]), Path(sys.argv[2])), indent=2, sort_keys=True))
