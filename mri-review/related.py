"""Image-only all-pairs checks. No IDs leave the private process."""
import hashlib
import itertools
import numpy as np
from reader import require, SHAPE


def matrices(x, support=False):
    n = len(x)
    xx = x.reshape(n,-1)
    dots = np.zeros((n,n),dtype=np.float64)
    for j in range(0,xx.shape[1],8192):
        block = xx[:,j:j+8192]
        v = np.asarray(block>0 if support else block,dtype=np.float64,order="C")
        # Each dot product is a sum of small integers exactly representable in a double.
        partial = np.dot(v,v.T)
        require(np.isfinite(partial).all() and np.array_equal(partial,partial.round()),
                "unexpected noninteger image product")
        dots += partial
    diag = np.diag(dots)
    require(np.array_equal(dots,dots.T) and diag.min()>0,"invalid Gram matrix")
    if support:
        return (diag[:,None]+diag[None,:]-2*dots).astype(np.int64)
    return dots/np.sqrt(diag[:,None]*diag[None,:])


def mask_edges(condition):
    return {(int(i),int(j)) for i,j in zip(*np.nonzero(np.triu(condition,1)))}


def initial(cache):
    x = np.empty((484,4,*SHAPE),dtype="u1")
    sequence = hashlib.sha256()
    ids = set()
    for i in range(484):
        x[i] = cache.get(i,"x")
        arr = x[i].tobytes()
        ids.add(hashlib.sha256(arr).digest())
        sequence.update(arr)
    require(len(ids)==484,"exact retained image repeat")
    cos = matrices(x)
    support = matrices(x,True)
    coarse = matrices(x[:,:,1::3,1::4,1::4].copy())
    return x,cos,support,coarse,sequence.hexdigest()


def components(n,edges):
    groups = list(range(n))
    for i,j in sorted(edges):
        a,b = sorted((groups[i],groups[j]))
        if a!=b:
            groups = [a if v==b else v for v in groups]
    return [tuple(j for j,x in enumerate(groups) if x==i) for i in sorted(set(groups))]


def local_edges(cos,support):
    return mask_edges((cos>=.98)|(support<=2048))


def compare(cache):
    x,cos,support,coarse,digest = initial(cache)
    edges = local_edges(cos,support)
    strong = mask_edges(cos>.999)
    checks = 0
    # Second implementation for every putative family edge, without the Gram identity.
    for i,j in edges:
        p,q = x[i],x[j]
        require(np.count_nonzero((p>0)!=(q>0))==support[i,j],"different support count")
        u,v = p.astype(np.float64),q.astype(np.float64)
        direct = float((u*v).sum()/np.sqrt((u*u).sum()*(v*v).sum()))
        require(abs(direct-cos[i,j])<1.e-12,"different paired cosine")
        checks+=1
    old = np.repeat(np.arange(3),[256,64,164])
    def count(a,b):
        return sum(int(old[i]==a and old[j]==b) for i,j in strong)
    worst = max(int(np.abs(x[i].astype(np.int16)-x[j]).max()) for i,j in strong)
    bits = sorted(int(v) for v in support[np.triu_indices(len(x),k=1)])
    near = len(mask_edges(support<=2048))
    summary = dict(images=len(x),cross_pairs=int(np.sum(old[:,None]!=old[None,:]))//2,
        comparisons=len(bits),retained_image_digest=digest,original_stop=len(mask_edges((coarse>.995)&(cos>.995))),
        strongest=len(strong),direct_checks=checks,unique_in_strongest=len(set(itertools.chain(*strong))),
        worst_byte_change=worst,nearest_lower=float(np.max(cos[cos<=.999])),
        minimum_strongest=float(min(cos[p] for p in strong)),ft=count(0,2),fd=count(0,1),dt=count(1,2),
        support_gap=[bits[near-1],bits[near]],low_support_distance=near,
        group_sensitivity={str(t):len(components(len(x),mask_edges(support<=t))) for t in (256,2048,3000)})
    return summary,edges,strong

