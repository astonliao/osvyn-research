"""Second archive traversal. Compare complete nonzero supports and all-plane block means."""
import gc
import gzip
import hashlib
import io
import itertools
import json
from pathlib import Path
import struct
import tarfile
import zlib

import numpy as np

from reader import require, Stream, TOTAL, MD5, PREFIX, SHAPE, digest
from related import matrices, mask_edges

POPCOUNT = np.array([bin(i).count("1") for i in range(256)],dtype="u1")


def scale(x):
    positive = x[x>0]
    return np.clip(np.round(x*(255./np.quantile(positive,.995))),0,255).astype("u1")


def whole_image(raw, prior):
    support, full = bytearray(),hashlib.sha256()
    pooled = np.empty_like(prior)
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as g:
        header = g.read(352)
        require(struct.unpack_from("<5h",header,40)==(4,240,240,155,4),"bad dimensions")
        for c in range(4):
            all_blocks = np.empty(SHAPE,dtype="f8")
            center = np.empty_like(all_blocks)
            for frame in range(31):
                block = g.read(5*240*240*4)
                full.update(block)
                x = np.frombuffer(block,"<f4").reshape(5,48,5,48,5)
                support.extend(np.packbits(x!=0).tobytes())
                all_blocks[frame] = x.mean(axis=(0,2,4),dtype=np.float64)
                center[frame] = x[2].sum(axis=(1,3),dtype=np.float64)/25
            require(np.array_equal(prior[c],scale(center)), "original grid disagreement")
            pooled[c] = scale(all_blocks)
        require(not g.read(1) and len(support)==4464000,"unexpected data")
    return zlib.compress(support,2),digest(support),full.hexdigest(),pooled


def equal_pairs(values):
    groups = {}
    for i,h in enumerate(values):
        groups.setdefault(h,[]).append(i)
    return {p for items in groups.values() for p in itertools.combinations(items,2)}


def archive(cache):
    stream = Stream()
    vol = np.empty((484,4,*SHAPE),dtype=np.uint8)
    names = {}
    frames, masks = set(),set()
    packed, supports, raw_hash, labels = [[None]*484 for _ in range(4)]
    nonempty = []
    with tarfile.open(fileobj=stream,mode="r|",bufsize=2**20) as tar:
        for member in tar:
            if not member.isfile():
                continue
            if member.name==PREFIX+"dataset.json":
                meta = json.loads(tar.extractfile(member).read())
                stems = [Path(pair["label"]).name[:-7] for pair in meta["training"]]
                names = {s:i for i,s in enumerate(sorted(stems,key=lambda x:hashlib.sha256(x.encode()).digest()))}
                require(len(names)==484,"unexpected keys")
                continue
            if not member.name.startswith((PREFIX+"imagesTr/BRATS_",PREFIX+"labelsTr/BRATS_")):
                continue
            i = names[Path(member.name).name[:-7]]
            raw = tar.extractfile(member).read()
            if member.name.startswith(PREFIX+"imagesTr/"):
                packed[i],supports[i],raw_hash[i],vol[i] = whole_image(raw,cache.get(i,"x"))
                frames.add(i)
            else:
                y = gzip.decompress(raw)
                require(struct.unpack_from("<4h",y,40)==(3,240,240,155),"bad label shape")
                mask = np.frombuffer(y,"u1",offset=352).reshape(155,240,240)
                sampled = mask.reshape(31,5,48,5,48,5)[:,2,:,2,:,2]
                require(np.array_equal(cache.get(i,"y"),sampled),"mask conversion disagreement")
                labels[i] = digest(y[352:])
                nonempty.append(bool(mask.any()))
                masks.add(i)
            if (len(frames)+len(masks))%32==0 or len(frames)+len(masks)==968:
                print("Native members",len(frames)+len(masks),"support MiB",sum(len(x) for x in packed if x)//2**20,flush=True)
            del raw
            gc.collect()
    while stream.read(2**20):
        pass
    stream.source.close()
    require(stream.md5.hexdigest()==MD5 and stream.pos==TOTAL and
            stream.sha.hexdigest()==json.loads(Path(__file__).with_name("source.json").read_text())["sha256"],
            "archive mismatch")
    require(len(frames)==len(masks)==484 and all(nonempty),"incomplete or empty native mask")
    return packed,supports,raw_hash,labels,vol


def hamming(a,b):
    x = np.frombuffer(zlib.decompress(a),"u1")
    y = np.frombuffer(zlib.decompress(b),"u1")
    return int(POPCOUNT[x^y].sum())


def collect(cache, inputs, edges):
    packed,supports,raw_hash,labels,vol = archive(cache)
    cos = matrices(vol)
    joined = set(edges)|mask_edges(cos>=.98)|equal_pairs(supports)|equal_pairs(raw_hash)
    report = dict(edges=[[i,j,hamming(packed[i],packed[j]),float(cos[i,j])] for i,j in sorted(joined)],
                  exact_signal=sorted(equal_pairs(raw_hash)), exact_support=sorted(equal_pairs(supports)),
                  support_fingerprint=digest("".join(supports).encode()),
                  signal_fingerprint=digest("".join(raw_hash).encode()))
    block = json.dumps(report,sort_keys=True)
    with (inputs/"native-private.json").open("x") as f:
        f.write(block)
    with (inputs/"label-digests.json").open("x") as f:
        f.write(json.dumps(labels))
    print("Native traversal complete",len(joined),"edges",digest(block.encode()),flush=True)

