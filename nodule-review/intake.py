"""Pinned reader for official candidate locations and evaluator inputs. Never execute archive code."""
import hashlib
from pathlib import Path
import sys,time
from urllib.request import urlopen
from urllib.error import HTTPError

BASE = 'https://zenodo.org/records/3723295/files/'
FILES = {
    'candidates_V2.zip': (11439452,'2d9c19aa140e6c6705bb81ee26742022'),
    'evaluationScript.zip': (21803068,'02680d438a80dc26eeff0c12e1942642'),
    'annotations.csv': (136986,'f4404df491aee6445a4485061bfdffdd')
}


def check(state,msg='source validation failed'):
    if not state:
        raise ValueError(msg)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def fetch(name,dest):
    size,digest = FILES[name]
    path = dest/name
    if path.is_file():
        data = path.read_bytes()
    else:
        data = bytearray()
        for delay in (0,120,300):
            time.sleep(delay)
            try:
                with urlopen(BASE+name,timeout=90) as f:
                    check(f.status==200 and f.url.startswith('https://'))
                    while True:
                        block = f.read(256*1024)
                        if not block:
                            break
                        data.extend(block)
                        check(len(data)<=size)
                        time.sleep(.06)
                break
            except HTTPError as exc:
                if exc.code not in (429,502,503,504) or delay==300:
                    raise
                print('Source deferred',name,exc.code,flush=True)
                data.clear()
    check(len(data)==size and hashlib.md5(data).hexdigest()==digest,'size or digest mismatch')
    if not path.is_file():
        path.write_bytes(data)
    return sha(data)


def acquire(dest):
    dest.mkdir(exist_ok=True,parents=True)
    for name in FILES:
        print('Checked',name,fetch(name,dest),flush=True)


if __name__=='__main__':
    acquire(Path(sys.argv[1]))
