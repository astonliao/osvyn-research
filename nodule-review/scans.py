"""One member at a time. Discard private image buffers after direct feature calculation."""
import csv
import hashlib
import http.client
import io
import json
import math
from pathlib import Path
import struct
import sys,time
import urllib.error
import urllib.request
import zipfile
import zlib
import numpy as np
from intake import check,sha,BASE,fetch
from sampling import Grid,ARMS,sample

HERE = Path(__file__).resolve().parent
ZIPS = json.loads((HERE/'subsets.json').read_text())
CANDIDATES = 'candidates_V2.zip'
BUFFER = 256*1024


def save(path,content):
    path.write_text(json.dumps(content,indent=2,sort_keys=True,allow_nan=False)+'\n')


class Tail(io.BytesIO):
    """The official ZIP64 locator refers to a byte position in the original file."""
    def __init__(self,raw,size):
        self.base = size-len(raw)
        super().__init__(raw)

    def seek(self,offset,whence=0):
        if not whence:
            offset -= self.base
        return self.base+super().seek(offset,whence)

    def tell(self):
        return self.base+super().tell()


class Source:
    """Resume an interrupted stream from exactly the next byte, rechecking range responses."""
    def __init__(self,name,pos=0):
        check(name in ZIPS)
        self.url = BASE+name
        self.pos = pos
        self.size = ZIPS[name]['size']
        self.content = None
        self.md5 = hashlib.md5()
        self.sha = hashlib.sha256()
        self.delay = 0

    def close(self):
        if self.content:
            self.content.close()
            self.content = None

    def connect(self):
        if self.pos:
            req = urllib.request.Request(self.url,headers={'Range':f'bytes={self.pos}-{self.size-1}'})
        else:
            req = self.url
        self.content = urllib.request.urlopen(req,timeout=120)
        f = self.content
        check(f.url.startswith('https://') and f.status==(206 if self.pos else 200))
        if self.pos:
            check(f.headers.get('Content-Range')==f'bytes {self.pos}-{self.size-1}/{self.size}')
        if f.headers.get('Content-Length'):
            check(int(f.headers['Content-Length'])==self.size-self.pos)

    def take(self,n):
        check(0<=n<=BUFFER and self.pos+n<=self.size)
        if not n:
            return b''
        for wait in (0,90,180,360,720):
            time.sleep(max(wait,self.delay))
            self.delay = 0
            try:
                if self.content is None:
                    self.connect()
                block = self.content.read(n)
                if len(block)!=n:
                    raise OSError('short response')
            except (urllib.error.URLError,http.client.HTTPException,OSError) as err:
                if isinstance(err,urllib.error.HTTPError):
                    retry = err.headers.get('Retry-After','')
                    if retry.isdigit():
                        self.delay = int(retry)
                    err.close()
                    if err.code not in (429,500,502,503,504):
                        raise
                self.close()
                print('Deferred at byte',self.pos,'reason',getattr(err,'code','interruption'),flush=True)
                if wait==720:
                    raise
                continue
            self.sha.update(block)
            self.md5.update(block)
            self.pos += n
            if self.pos//(256<<20)!=(self.pos-n)//(256<<20):
                print('Streamed MiB',self.pos>>20,flush=True)
            time.sleep(n/(8<<20))
            return block
        raise ValueError('unavailable')


def inventory(which,cache):
    name = 'subset%d.zip'%which
    size = ZIPS[name]['size']
    path = cache/('tail%d.bin'%which)
    if not path.exists():
        source = Source(name,size-131072)
        try:
            tail = source.take(131072)
        finally:
            source.close()
        path.write_bytes(tail)
    tail = path.read_bytes()
    check(len(tail)==131072)
    with zipfile.ZipFile(Tail(tail,size)) as z:
        files = sorted(z.infolist(),key=lambda item:item.header_offset)
    check(len(files)%2==0 and 150<len(files)<205)
    pairs = []
    for a,b in zip(files[::2],files[1::2]):
        x = Path(a.filename)
        check(x.suffix=='.mhd' and str(x.with_suffix('.raw'))==b.filename)
        check(a.file_size<10000 and b.file_size<690*(1<<20))
        check(a.compress_type==b.compress_type==8 and a.flag_bits==b.flag_bits==0)
        pairs.append((x.stem,a,b))
    check(len({i for i,_,_ in pairs})==len(pairs))
    return pairs


def gather(base,keys):
    """Select complete scans. No candidate class or score is used to sample the CT."""
    points = {key:[] for key in keys}
    fetch(CANDIDATES,base)
    with zipfile.ZipFile(base/CANDIDATES) as z:
        check(z.namelist()==['candidates_V2.csv'] and z.infolist()[0].file_size==72058556)
        with z.open('candidates_V2.csv') as f:
            rows = csv.reader(io.TextIOWrapper(f,encoding='ascii',newline=''))
            check(next(rows)==['seriesuid','coordX','coordY','coordZ','class'])
            for k,x,y,t,_ in rows:
                if k in points:
                    points[k].append((float(x),float(y),float(t)))
    check(all(0<len(v)<8000 for v in points.values()))
    return {k:np.asarray(a) for k,a in points.items()}


def read(source,file,buffer):
    check(source.pos==file.header_offset and len(buffer)==file.file_size)
    header = source.take(30)
    check(header[:4]==b'PK\x03\x04')
    flags,kind = struct.unpack_from('<HH',header,6)
    crc,packed,real,namelen,extra = struct.unpack_from('<IIIHH',header,14)
    check((flags,kind,crc,packed,real)==(0,8,file.CRC,file.compress_size,file.file_size))
    check(source.take(namelen).decode()==file.filename)
    source.take(extra)
    unpack = zlib.decompressobj(-15)
    remaining = packed
    written = 0
    checksum = 0
    while remaining:
        n = min(remaining,BUFFER)
        buf = source.take(n)
        remaining -= n
        while buf:
            output = unpack.decompress(buf,1<<20)
            buf = unpack.unconsumed_tail
            t = written+len(output)
            check(t<=real)
            buffer[written:t] = output
            checksum = zlib.crc32(output,checksum)
            written = t
    check(unpack.eof and not unpack.unused_data and written==real and checksum==crc,'member CRC')


def features(source,a,b,points):
    buf = bytearray(a.file_size)
    read(source,a,buf)
    grid = Grid(buf,Path(b.filename).name)
    check(grid.bytes==b.file_size)
    raw = np.empty(grid.shape[::-1],dtype='<i2')
    view = memoryview(raw).cast('B')
    read(source,b,view)
    raw_digest = sha(view)
    blocks,pads,missing = [],[],[]
    for mode in ARMS:
        v,n,m = sample(raw,grid,points,mode)
        blocks.append(v)
        pads.append(n)
        missing.append(m)
    check(len(set(missing))==1 and not missing[0],'candidate center outside grid')
    data = np.stack(blocks,axis=1)
    check(np.array_equal(data[:,:,0],np.repeat(data[:,0:1,0],3,axis=1)))
    return data.tobytes(),dict(positions=len(points),padded=pads,outside=missing[0],
        orientation=list(map(int,grid.signs)),raw=raw_digest,header=sha(buf))


def stream(which,cache,out):
    name = 'subset%d.zip'%which
    pairs = inventory(which,cache)
    points = gather(cache,[k for k,_,_ in pairs])
    check(not (out/'receipt.json').exists(),'already processed')
    out.mkdir(parents=True,exist_ok=True)
    print('Subset',which,'complete scans',len(pairs),'candidates',sum(map(len,points.values())),flush=True)
    details = []
    source = Source(name)
    try:
        for j,(key,a,b) in enumerate(pairs):
            blob,meta = features(source,a,b,points[key])
            check(len(blob)==111*len(points[key]))
            path = out/('%03d.bin'%j)
            if path.exists():
                check(path.read_bytes()==blob,'changed feature block')
            else:
                path.write_bytes(blob)
            meta['features'] = sha(blob)
            meta['centers'] = sha(points[key].tobytes())
            details.append(meta)
            print('Processed subset',which,'scan',j+1,'of',len(pairs),flush=True)
        while source.pos<source.size:
            source.take(min(source.size-source.pos,BUFFER))
    finally:
        source.close()
    check(source.pos==source.size and source.md5.hexdigest()==ZIPS[name]['md5'],'archive integrity')
    save(out/'receipt.json',dict(subset=which,bytes=source.pos,md5=source.md5.hexdigest(),
        sha256=source.sha.hexdigest(),directory=sha((cache/('tail%d.bin'%which)).read_bytes()),members=details))
    print('Archive and all members verified for subset',which,flush=True)


if __name__=='__main__':
    stream(int(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]))
