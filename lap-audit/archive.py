"""Verify the full publisher archive while retaining only time-trial data for the agent and notes."""
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
import zipfile

URL = 'https://zenodo.org/records/7955278/files/racing_data.zip'
SIZE = 445888021
MD5 = 'a12282530d8f4b762f2fc8bb014a292e'
DIRECTORY = 445804631
START, END = 76792700,93513679
PIECES = [('header',0,17000),('trial',START,END),('directory',DIRECTORY,SIZE)]
HERE = Path(__file__).resolve().parent


def check(ok, message='archive mismatch'):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fetch(folder):
    folder.mkdir(parents=True,exist_ok=True)
    for pause in (0,120,300):
        time.sleep(pause)
        try:
            blocks = {k:bytearray() for k,_,_ in PIECES}
            md5,whole = hashlib.md5(),hashlib.sha256()
            offset = 0
            with urllib.request.urlopen(URL,timeout=90) as f:
                check(f.status==200 and f.url.startswith('https://'))
                while True:
                    data = f.read(256*1024)
                    if not data:
                        break
                    stop = offset+len(data)
                    check(stop<=SIZE)
                    md5.update(data)
                    whole.update(data)
                    for key,a,b in PIECES:
                        if offset<b and a<stop:
                            blocks[key].extend(data[max(a-offset,0):min(stop,b)-offset])
                    if stop//(64<<20)!=offset//(64<<20):
                        print('Processed',stop,'bytes',flush=True)
                    offset = stop
                    time.sleep(.04)
            check(offset==SIZE and md5.hexdigest()==MD5,'publisher digest')
            for name,buf in blocks.items():
                (folder/(name+'.bin')).write_bytes(buf)
            meta = dict(url=URL,md5=md5.hexdigest(),sha256=whole.hexdigest(),bytes=offset,
                        pieces={k:sha(v) for k,v in blocks.items()})
            (folder/'verified.json').write_text(json.dumps(meta,sort_keys=True,indent=2)+'\n')
            print('Verified publisher MD5 and complete byte count',offset,flush=True)
            return
        except urllib.error.HTTPError as e:
            if pause==300 or e.code not in (429,502,503,504):
                raise
            print('HTTP',e.code,'pausing before retry',flush=True)


class Trials:
    def __init__(self,folder,initial=False):
        meta = json.loads((folder/'verified.json').read_text())
        check(meta['md5']==MD5 and meta['bytes']==SIZE)
        if not initial:
            check(meta==json.loads((HERE/'source.json').read_text()))
        self.slices = {}
        for k,a,b in PIECES:
            raw = (folder/(k+'.bin')).read_bytes()
            check(len(raw)==b-a and sha(raw)==meta['pieces'][k])
            self.slices[k] = (a,raw)
        with zipfile.ZipFile(io.BytesIO(self.slices['directory'][1])) as z:
            items = z.infolist()
        check(len(items)==583 and len({i.filename for i in items})==583)
        self.items = {}
        self.docs = {}
        for f in items:
            match = re.fullmatch(r'racing_data/2_time_trial_data/swift/flight_([0-9]+)_pilot_swift.csv',f.filename)
            if match:
                self.items[int(match[1])] = f
            elif f.filename.startswith('racing_data/3_quadrotor_racing_code/') and f.filename.endswith(('.yaml','.py')):
                self.docs[Path(f.filename).name] = f
        check(sorted(self.items)==list(range(1,187)))
        check(min(f.header_offset+DIRECTORY for f in self.items.values())==START)

    def member(self,f,key):
        start,blob = self.slices[key]
        i = f.header_offset+DIRECTORY-start
        check(0<=i<len(blob)-30 and f.file_size<=4_000_000 and f.compress_type in (0,8))
        check(blob[i:i+4]==b'PK\x03\x04')
        n,t = struct.unpack_from('<HH',blob,i+26)
        check(blob[i+30:i+30+n].decode()==f.filename)
        a = i+30+n+t
        buf = blob[a:a+f.compress_size]
        check(len(buf)==f.compress_size)
        if f.compress_type==8:
            inflator = zlib.decompressobj(-15)
            buf = inflator.decompress(buf,4_000_001)
            check(inflator.eof and not inflator.unused_data)
        check(len(buf)==f.file_size and zlib.crc32(buf)==f.CRC)
        return buf

    def document(self,name):
        return self.member(self.docs[name],'header').decode()

    def bytes(self,i):
        return self.member(self.items[i],'trial')

    def rows(self,i):
        reader = csv.DictReader(io.StringIO(self.bytes(i).decode()))
        keys = ['t','px','py','pz','acc_gate_idx']
        check(reader.fieldnames and set(keys)<=set(reader.fieldnames))
        for r in reader:
            yield tuple(float(r[k]) for k in keys)


if __name__=='__main__':
    where = Path(sys.argv[1])
    fetch(where)
    init = sys.argv[2:]==['--inventory'] and not (HERE/'source.json').exists()
    data = Trials(where,initial=init)
    hashes = [sha(data.bytes(i)) for i in sorted(data.items)]
    print('Verified 186 CSV members, distinct byte digests',len(set(hashes)))
    print('Fields',data.bytes(1).splitlines()[0].decode()[:500])
