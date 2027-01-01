"""Read only designated AI4Mars 0.6 members. No ZIP paths are extracted."""
import collections
import hashlib
import io
import json
from pathlib import Path
import re
import struct
import subprocess
import zipfile
import zlib
import numpy as np
from PIL import Image

URL = "https://zenodo.org/records/15995036/files/ai4mars-dataset-merged-0.6.zip?download=1"
START = 16205820424
SIZE = 16232481989
INDEX = "4639b3c27aa03445b4ccc1870f65f2716ce251b4765cbacaf566f130236d676c"
ROOT = Path(__file__).resolve().parent
SIDE = 96


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def fetch(start, end):
    require(0 <= start < end <= SIZE and end-start <= 8000000, "range")
    p = subprocess.run(["curl", "-qfsSL", "--max-time", "100", "--retry", "3", "--retry-max-time", "360",
                        "--proto", "=https", "--range", f"{start}-{end-1}", "--limit-rate", "1500k",
                        "--max-filesize", str(end-start), URL], capture_output=True)
    if p.returncode or len(p.stdout) != end-start:
        raise IOError(f"Retrieval failed at {start}, curl {p.returncode}. Retry later with same cache.")
    return p.stdout


class Tail(io.BytesIO):
    def seek(self, pos, whence=0):
        return super().seek(pos-START if whence == 0 else pos, whence) + START

    def tell(self):
        return super().tell() + START


def index(dest):
    dest.mkdir(exist_ok=True, parents=True)
    blob = bytearray()
    for i in range(START, SIZE, 8000000):
        path = dest / f"index-{i}.bin"
        if not path.exists():
            path.write_bytes(fetch(i, min(i+8000000, SIZE)))
        blob.extend(path.read_bytes())
    require(digest(blob) == INDEX, "directory mismatch")
    out = collections.defaultdict(dict)
    with zipfile.ZipFile(Tail(blob)) as z:
        require(len(z.infolist()) == 146179, "directory length")
        for m in z.infolist():
            if m.is_dir():
                continue
            group, _, name = m.filename.split("/", 1)[1].rpartition("/")
            if name.endswith((".png", ".JPG")) and (group.startswith("msl/ncam/") or
                    group.startswith("mer/labels/test/") or group == "mer/images/test"):
                require(name not in out[group], "duplicate member")
                out[group][name] = m
    return out


def read(member, raw, start):
    i = member.header_offset-start
    require(i >= 0 and raw[i:i+4] == b"PK\x03\x04", "header")
    l1, l2 = struct.unpack_from("<HH", raw, i+26)
    k = i+30+l1+l2
    require(raw[i+30:i+30+l1].decode() == member.filename, "file identity")
    block = raw[k:k+member.compress_size]
    require(len(block) == member.compress_size and member.compress_type in [0, 8]
            and member.file_size <= 8000000, "unsupported member")
    if member.compress_type:
        inflater = zlib.decompressobj(-15)
        data = inflater.decompress(block, member.file_size+1)
        require(inflater.eof and not inflater.unused_data, "deflate")
    else:
        data = block
    require(len(data) == member.file_size and zlib.crc32(data) == member.CRC, "ZIP integrity")
    return data


def windows(pool, n):
    require(len(pool) > 16*n, "insufficient pool")
    return [key for j in range(n) for key in pool[(2*j+1)*len(pool)//(2*n)-8:(2*j+1)*len(pool)//(2*n)+8]]


def members(groups):
    images = {n[:-4]: m for n, m in groups["msl/ncam/images/edr"].items()}
    training = {n[:-4]: m for n, m in groups["msl/ncam/labels/train"].items()}
    expert = {n[:-11] for n in groups["msl/ncam/labels/test/masked-gold-min1-100agree"]}
    require(len(expert) == 322 and len(training) == 16064 and set(training) | expert <= images.keys(),
            "missing Curiosity frame")
    motion = lambda n: n[18:25]
    clock = lambda n: int(n[4:13])
    loc = {motion(n) for n in training}
    eligible = sorted(n for n in training if n.startswith("NLB_"))
    cut = 4*len(eligible)//5
    train = windows([n for n in eligible[:cut] if clock(n) < clock(eligible[cut])-1000000], 24)
    train_sites = {motion(n) for n in train}
    dev = windows([n for n in eligible[cut:] if motion(n) not in train_sites], 6)
    require(len(set(train + dev)) == 480 and min(map(clock, dev))-max(map(clock, train)) > 1000000,
            "time separation")
    require(not train_sites & set(map(motion, dev)), "motion overlap")
    metadata = dict(standard_train=len(training), standard_expert=len(expert),
                    shared_keys=len(expert & training.keys()), expert_frames_sharing_motion=sum(
                        motion(n) in loc for n in expert), expert_distinct_motions=len(set(map(motion, expert))),
                    train_motions=len(train_sites), dev_motions=len(set(map(motion, dev))),
                    gap=min(map(clock, dev))-max(map(clock, train)))
    rows = []
    requests = []
    for part, names in (("train", train), ("dev", dev)):
        for n in names:
            i = len(rows)
            rows.append([part, n, motion(n), clock(n)])
            requests.extend([(images[n], i, 0), (training[n], i, 1)])
    raw = collections.defaultdict(list)
    days = collections.defaultdict(set)
    for name, m in sorted(groups["mer/labels/test/raw_unmerged"].items()):
        raw[name[:27]].append(m)
        days[name[:27]].add(int(re.search(r"_SOL(\d+)_", name)[1]))
    require(len(raw) == 204 and sum(map(len, raw.values())) == 559, "raw coverage")
    merged = []
    for v in (1, 2, 3):
        g = groups[f"mer/labels/test/masked-gold-min{v}-100agree"]
        table = {n[:27]: m for n, m in g.items()}
        require(len(table) == len(g) == 204 and table.keys() == raw.keys(), "missing merge")
        merged.append(table)
    for name, image in sorted(groups["mer/images/test"].items()):
        key = name[:-4]
        require(len(days[key]) == 1 and key[0] in "12", "sol or vehicle")
        i = len(rows)
        rows.append(["test", key, key[0]+key[14:18], next(iter(days[key]))])
        for j, member in enumerate([image] + [m[key] for m in merged] + raw[key]):
            requests.append((member, i, j))
    require(len(rows) == 684, "missing frames")
    metadata.update(raw_histogram=dict(sorted(collections.Counter(map(len, raw.values())).items())),
                    rovers={k: sum(n.startswith(k) for n in raw) for k in "12"},
                    rover_sols=len({(r[1][0], r[3]) for r in rows[480:]}))
    return rows, metadata, sorted(requests, key=lambda x: x[0].header_offset)


def batches(requests):
    batch = []
    for m, i, j in requests:
        start = m.header_offset
        end = start + m.compress_size + 600
        if batch and (end-lo > 8000000 or start-hi > 1350000):
            yield lo, hi, batch
            batch = []
        if not batch:
            lo = start
        hi = end
        batch.append((m, i, j))
    if batch:
        yield lo, hi, batch


def pixels(data, image):
    with Image.open(io.BytesIO(data)) as im:
        require(im.width == im.height == 1024 and im.mode in ("L", "P", "RGB"), "image layout")
        if image:
            require(im.format == "JPEG", "image type")
            return np.array(im.convert("L").resize((SIDE, SIDE), Image.Resampling.BOX))
        require(im.format == "PNG", "mask type")
        x = np.asarray(im.resize((SIDE, SIDE), Image.Resampling.NEAREST))
        if x.ndim == 3:
            require(np.array_equal(x[..., 0], x[..., 1]) and np.array_equal(x[..., 0], x[..., 2]),
                    "mask channels disagree")
            x = x[..., 0]
        require(x.dtype == np.uint8 and np.all((x < 4) | (x == 255)), "mask coding")
        return x.copy()


def collect(dest, directory=None):
    dest.mkdir(exist_ok=True, parents=True)
    groups = index(directory if directory else dest)
    rows, meta, requests = members(groups)
    del groups
    hashes = {}
    for b, (lo, hi, batch) in enumerate(batches(requests)):
        path = dest / f"batch-{b:03}.npz"
        if not path.exists():
            raw = fetch(lo, hi)
            arrays = {}
            for m, i, j in batch:
                data = read(m, raw, lo)
                key = f"r{i}_{j}"
                try:
                    arrays[key] = pixels(data, j == 0)
                except ValueError:
                    with Image.open(io.BytesIO(data)) as im:
                        print("Unexpected layout at", key, im.size, im.mode, im.format, flush=True)
                    raise
                arrays["sha_"+key] = np.frombuffer(hashlib.sha256(data).digest(), dtype="u1")
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **arrays)
            tmp.replace(path)
            print("Verified range", b, len(batch), hi-lo, flush=True)
        with np.load(path, allow_pickle=False) as data:
            for m, i, j in batch:
                key = f"r{i}_{j}"
                hashes[key] = [data["sha_"+key].tobytes().hex(), digest(data[key].tobytes())]
    report = dict(index=INDEX, members=len(requests), selected=digest(json.dumps(
        hashes, sort_keys=True).encode()), rows=digest(json.dumps(rows).encode()), metadata=meta)
    return json.loads(json.dumps(report)), rows


def arrays(dest, parts):
    sources, rows = collect(dest)
    require(sources == json.loads((ROOT / "source.json").read_text()), "source receipt")
    result = {i: {} for i, row in enumerate(rows) if row[0] in parts}
    for path in sorted(dest.glob("batch-*.npz")):
        with np.load(path, allow_pickle=False) as x:
            for k in x.files:
                if k.startswith("sha_"):
                    continue
                i, j = map(int, k[1:].split("_"))
                if i in result:
                    require(j not in result[i], "extra cache entry")
                    result[i][j] = x[k]
    return rows, result
