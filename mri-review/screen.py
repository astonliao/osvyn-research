"""Screen using images only. Keep subject keys, pairs and arrays local."""
import hashlib
import math
import numpy as np
from reader import require, digest


def small(x):
    return x[:,1::3,1::4,1::4].ravel().astype(np.float64)


def cosine(a, b):
    x = a.ravel().astype(np.float64)
    y = b.ravel().astype(np.float64)
    return float((x*y).sum()/math.sqrt(float((x*x).sum()*(y*y).sum())))


def screen(cache):
    vectors = []
    seen = set()
    h = hashlib.sha256()
    for i in range(484):
        x = cache.get(i,"x")
        h.update(x.tobytes())
        seen.add(digest(x.tobytes()))
        v = small(x)
        norm = math.sqrt(float(np.sum(v*v)))
        require(norm > 0, "empty screen sample")
        vectors.append(v/norm)
    require(len(seen) == 484, "identical retained images")
    z = np.stack(vectors)
    scores = np.einsum("ik,jk->ij",z,z)
    np.fill_diagonal(scores, -1)
    groups = np.repeat(np.arange(3), [256,64,164])
    across = np.where(groups[:,None] != groups[None,:], scores, -1)
    top = np.unravel_index(across.argmax(),across.shape)
    pairs = {tuple(sorted(top))}
    pairs.update(zip(*np.nonzero(np.triu(scores>.995,1))))
    checked = {p:cosine(cache.get(p[0],"x"),cache.get(p[1],"x")) for p in pairs}
    require(max(checked.values()) <= .995, "possible shared subject, investigate before proceeding")
    return dict(images=len(seen), cross_pairs=int(np.sum(groups[:,None] != groups[None,:]))//2,
                retained_image_digest=h.hexdigest(), sampled_max=float(scores.max()),
                cross_max=float(across.max()), cross_pair_full=checked[tuple(sorted(top))],
                inspected=len(pairs), max_inspected_full=max(checked.values()))

