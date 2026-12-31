"""Stream the permitted public image and contour members. Never extract a folder or load a notebook."""
import collections
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import zipfile
import zlib
from PIL import Image

URL = 'https://ndownloader.figshare.com/files/35013982'
SIZE = 590857635


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def fetch(start,end):
    if not 0 <= start < end <= SIZE or end-start > 8500000:
        raise ValueError('Unexpected range')
    raw = subprocess.check_output(['curl','-qfsSL','--retry','2','--max-time','55',
          '--proto','=https','--max-filesize',str(end-start),'--limit-rate','1650k',
          '--range',f'{start}-{end-1}',URL])
    if len(raw) != end-start:
        raise ValueError('Range retrieval failed')
    return raw


class Reader(io.RawIOBase):
    def __init__(self):
        self.cursor = 0
        self.tail = fetch(SIZE-2000000,SIZE)
        self.start = 0
        self.chunk = b''

    def seekable(self):
        return True

    def seek(self,n,whence=0):
        self.cursor = (0,self.cursor,SIZE)[whence]+n
        return self.cursor

    def tell(self):
        return self.cursor

    def read(self,n=-1):
        a = self.cursor
        b = SIZE if n<0 else min(SIZE,a+n)
        self.cursor = b
        if self.start<=a and b<=self.start+len(self.chunk):
            return self.chunk[a-self.start:b-self.start]
        if SIZE-len(self.tail)<=a<=b<=SIZE:
            return self.tail[a-SIZE+len(self.tail):b-SIZE+len(self.tail)]
        raise ValueError('ZIP layout changed')


def inventory(archive):
    out = {}
    for m in archive.infolist():
        p = Path(m.filename)
        if '__MACOSX' in p.parts:
            continue
        match = re.fullmatch(r'(Opht_cont_)?(RET[0-9]{3}(?:OD|OS))\.jpg',p.name)
        if match:
            marked = bool(match[1])
            if p.parent.name != ('ImagesWithContours' if marked else 'FundusImages'):
                raise ValueError('Unexpected image path')
            key = match[2]+('.marked' if marked else '.raw')
        else:
            match = re.fullmatch(r'(RET[0-9]{3}(?:OD|OS))_(cup|disc)_exp([12])\.txt',p.name)
            if not match or 'expertssegmentations' not in m.filename.lower():
                continue
            key = match[1]+'.'+match[2]+match[3]
        if key in out or m.file_size>1300000 or m.compress_size>1300000:
            raise ValueError('Invalid archive inventory')
        out[key] = m
    people = sorted({key[3:6] for key in out})
    kinds = ['raw','marked','cup1','cup2','disc1','disc2']
    if len(people)!=244 or set(out)!={'RET'+k+s+'.'+t for k in people for s in ('OD','OS') for t in kinds}:
        raise ValueError('Require 244 complete records')
    return out


def convert(key,b):
    if key.endswith(('.raw','.marked')):
        with Image.open(io.BytesIO(b)) as im:
            if im.format!='JPEG' or im.size!=(2576,1934) or im.mode!='RGB':
                raise ValueError('Unexpected image type or resolution')
            im.draft('RGB',(310,228))
            im.load()
            if im.size!=(322,242):
                raise ValueError('Unexpected JPEG decoder scale')
            out = io.BytesIO()
            im.save(out,format='PNG',compress_level=1)
            return out.getvalue()
    if len(b)>80000:
        raise ValueError('Unexpected annotation size')
    points = [tuple(map(float,row.replace(',',' ').split()))
              for row in b.decode('utf-8-sig').strip().splitlines() if row.strip()]
    if len(points)<3 or not all(len(v)==2 and 0<=v[0]<=2576 and 0<=v[1]<=1934 for v in points):
        raise ValueError('Invalid contour coordinates')
    return b


def batches(items):
    batch = []
    for key,m in sorted(items.items(),key=lambda v:v[1].header_offset):
        a = m.header_offset
        b = min(SIZE,a+m.compress_size+512)
        if batch and b-lo>7800000:
            yield lo,hi,batch
            batch = []
        if not batch:
            lo = a
        hi = b
        batch.append((key,m))
    if batch:
        yield lo,hi,batch


def ingest(dest,callback=None):
    dest.mkdir(exist_ok=True,parents=True)
    f = Reader()
    with zipfile.ZipFile(f) as z:
        items = inventory(z)
        marker = dest/'progress.json'
        track = json.loads(marker.read_text()) if marker.exists() else {}
        for i,(a,b,batch) in enumerate(batches(items)):
            if callback:
                callback()
            if all(key in track and (dest/key).is_file() and
                   digest((dest/key).read_bytes())==track[key][1] for key,m in batch):
                continue
            f.start = a
            f.chunk = fetch(a,b)
            for key,m in batch:
                raw = z.read(m)
                converted = convert(key,raw)
                (dest/key).write_bytes(converted)
                track[key] = [digest(raw),digest(converted)]
            tmp = dest/'progress.tmp'
            tmp.write_text(json.dumps(track,sort_keys=True))
            tmp.replace(marker)
            print('Processed range',i+1,'members',len(track),flush=True)
    if set(track)!=set(items):
        raise ValueError('Cache inventory mismatch')
    return dict(files=len(items),source=digest(''.join(track[k][0] for k in sorted(track)).encode()),
                transformed=digest(''.join(track[k][1] for k in sorted(track)).encode()))


if __name__=='__main__':
    print(json.dumps(ingest(Path(sys.argv[1]))))
