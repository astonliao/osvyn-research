"""One pass through MSD Task01. No archive paths or subject keys written to disk."""
import gc
import gzip
import io
import hashlib
import http.client
import json
from pathlib import Path
import re
import struct
import tarfile
import time
import urllib.request
import zlib

import numpy as np

URL = "https://msd-for-monai.s3.us-west-2.amazonaws.com/Task01_BrainTumour.tar"
TOTAL = 7608266240
MD5 = "240a19d752f0d9e9101544901065d872"
PREFIX = "Task01_BrainTumour/"
SHAPE = (31, 48, 48)
HERE = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Stream:
    """Retry only interrupted transfers, keeping byte offset, ETag and both running digests."""

    def __init__(self):
        self.pos = 0
        self.md5 = hashlib.md5()
        self.sha = hashlib.sha256()
        self.source = None
        self.tag = None
        self.failures = 0
        self.start = time.monotonic()

    def read(self, n):
        n = min(n, TOTAL - self.pos)
        out = bytearray()
        while len(out) < n:
            try:
                if self.source is None:
                    headers = {"Range": f"bytes={self.pos}-", "Accept-Encoding": "identity"}
                    if self.tag:
                        headers["If-Match"] = self.tag
                    self.source = urllib.request.urlopen(urllib.request.Request(URL, headers=headers), timeout=45)
                    h = self.source.headers
                    require(self.source.status == 206 and h.get("Content-Range") ==
                            f"bytes {self.pos}-{TOTAL-1}/{TOTAL}", "incorrect byte range")
                    require(h.get("ETag") and (not self.tag or h["ETag"] == self.tag), "object changed")
                    self.tag = h["ETag"]
                data = self.source.read(min(1024**2, n - len(out)))
                if not data:
                    raise EOFError
            except (EOFError, OSError, http.client.HTTPException):
                if self.source:
                    self.source.close()
                self.source = None
                self.failures += 1
                if self.failures > 6:
                    raise RuntimeError("Repeated source failures, stopped") from None
                time.sleep(10 * self.failures)
                continue
            self.md5.update(data)
            self.sha.update(data)
            self.pos += len(data)
            out.extend(data)
            wait = self.pos / (8 * 1024**2) - (time.monotonic() - self.start)
            if wait > 0:
                time.sleep(wait)
        return bytes(out)


def decode(data, image):
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as source:
        result = read_grid(source, image)
        require(not source.read(1), "excess image data")
        return result


def read_grid(source, image):
    buf = source.read(352)
    require(len(buf) == 352, "short header")
    def at(fmt, start):
        return struct.unpack_from("<" + fmt, buf, start)
    require(at("i", 0) == (348,) and buf[344:348] == b"n+1\x00", "invalid NIfTI")
    dims = (4,240,240,155,4) if image else (3,240,240,155,1)
    require(at("5h", 40) == dims, "unexpected grid")
    require(at("hh", 70) == ((16,32) if image else (2,8)), "invalid type")
    require(at("3f",108) == (352.,1.,0.) and at("3f",80) == (1.,1.,1.), "invalid scale")
    require(at("h",254)[0] > 0 and at("12f",280) == (1,0,0,0,0,1,0,0,0,0,1,0), "invalid alignment")
    out = np.empty((4 if image else 1, *SHAPE), dtype=np.uint8)
    for i in range(len(out)):
        means = np.empty(SHAPE, dtype=np.float64) if image else None
        for j in range(31):
            length = 5*240*240*(4 if image else 1)
            block = source.read(length)
            require(len(block) == length, "short grid")
            a = np.frombuffer(block, dtype="<f4" if image else "u1").reshape(5,240,240)
            if not image:
                require(a.max() <= 3, "invalid class")
                out[i,j] = a[2,2::5,2::5]
            else:
                require(np.isfinite(a).all(), "nonfinite image")
                means[j] = a[2].reshape(48,5,48,5).mean(axis=(1,3), dtype=np.float64)
        if not image:
            return out[0]
        pos = means[means > 0]
        require(len(pos) > 0, "empty sequence")
        out[i] = np.rint(np.clip(means * (255.0 / np.percentile(pos,99.5)),0,255))
    return out


def catalog(raw):
    meta = json.loads(raw)
    require(meta["licence"] == "CC-BY-SA 4.0" and meta["numTraining"] == 484 and
            meta["numTest"] == 266 and len(meta["test"]) == 266 and len(meta["training"]) == 484,
            "changed terms or counts")
    require(meta["labels"] == dict(zip("0123", ["background","edema","non-enhancing tumor","enhancing tumour"]))
            and meta["modality"] == dict(zip("0123", ["FLAIR","T1w","t1gd","T2w"])), "changed coding")
    keys = set()
    for row in meta["training"]:
        m = re.fullmatch(r"\./imagesTr/(BRATS_\d+)\.nii\.gz", row["image"])
        require(m and row["label"] == "./labelsTr/" + m[1] + ".nii.gz", "missing pair")
        keys.add(m[1])
    unlab = {Path(s).name.split(".")[0] for s in meta["test"]}
    require(len(keys) == 484 and len(unlab) == 266 and not (keys & unlab), "overlap")
    return {k:i for i,k in enumerate(sorted(keys, key=lambda s:digest(s.encode("ascii"))))}


def item(root, i, kind):
    return root / f"{i:03d}.{kind}.z"


def fetch(root):
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    stream = Stream()
    seen, fingerprints, checksums = set(), set(), {}
    keys = None
    with tarfile.open(fileobj=stream, mode="r|", bufsize=1024**2) as tar:
        for member in tar:
            if not member.isfile():
                continue
            rel = member.name[len(PREFIX):] if member.name.startswith(PREFIX) else ""
            if rel == "dataset.json":
                require(keys is None and member.size <= 100000, "invalid catalog")
                keys = catalog(tar.extractfile(member).read())
                print("484 labeled cases. Catalog and codebook confirmed.", flush=True)
            m = re.fullmatch(r"(imagesTr|labelsTr)/(BRATS_\d+)\.nii\.gz", rel)
            if not m:
                continue
            require(keys and m[2] in keys and member.size < 96*1024**2, "unexpected member")
            i = keys[m[2]]
            kind = "x" if m[1] == "imagesTr" else "y"
            require((i, kind) not in seen, "duplicate record")
            data = tar.extractfile(member).read()
            arr = decode(data, kind == "x")
            if kind == "x":
                fp = digest(arr.tobytes())
                require(fp not in fingerprints, "repeated sampled image, investigate")
                fingerprints.add(fp)
            f = item(root, i, kind)
            packed = zlib.compress(arr.tobytes(), 3)
            f.write_bytes(packed)
            checksums[f.name] = digest(packed)
            seen.add((i, kind))
            del data, arr
            gc.collect()
            if len(seen)%20 == 0 or len(seen) in (1,484,485,968):
                print(len(seen), "members", stream.pos, "bytes processed", flush=True)
    while stream.read(1024**2):
        pass
    stream.source.close()
    require(stream.pos == TOTAL and stream.md5.hexdigest() == MD5, "archive failed published checksum")
    require(len(fingerprints)==484 and len(seen)==968, "incomplete dataset")
    report = dict(md5=MD5, sha256=stream.sha.hexdigest(), size=TOTAL, cases=len(fingerprints), members=len(seen))
    pin = HERE/"source.json"
    if pin.is_file():
        require(report == json.loads(pin.read_text()), "unexpected source")
    (root/"verified.json").write_text(json.dumps(dict(archive=report, files=checksums), sort_keys=True))
    return report


class Cache:
    def __init__(self, root):
        self.root = root
        info = json.loads((root/"verified.json").read_text())
        require(info["archive"] == json.loads((HERE/"source.json").read_text()), "unexpected source")
        self.files = info["files"]
        require(len(self.files)==968, "missing members")

    def get(self, i, kind):
        require(0 <= i < 484 and kind in ("x","y"), "invalid request")
        f = item(self.root, i, kind)
        raw = f.read_bytes()
        require(digest(raw) == self.files[f.name], "cache verification failed")
        shape = (4, *SHAPE) if kind == "x" else SHAPE
        return np.frombuffer(zlib.decompress(raw), dtype="u1").reshape(shape)

