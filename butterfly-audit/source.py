"""Fixed CC0 Smithsonian cohort. Fetch from the institution, never from a training mirror."""
from pathlib import Path
import hashlib
import io
import json
import re
import sys
import time
import urllib.request

from PIL import Image

HERE = Path(__file__).resolve().parent
META = 'https://smithsonian-open-access.s3-us-west-2.amazonaws.com/metadata/edan/nmnheducation/'
IMAGE = 'https://ids.si.edu/ids/deliveryService?id='
FAMILIES = 'Papilionidae Nymphalidae Pieridae Hesperiidae Riodinidae Lycaenidae'.split()


def check(ok, msg='invalid source'):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def select(records):
    out = []
    for block, record, usnm, family, scientific, ark, media, meta, name in records:
        if len(family) != 1 or family[0] not in FAMILIES:
            continue
        match = re.search(r'_(001|Mask)(-000001)?$', name)
        if not match:
            continue
        check((media, meta) == ('CC0', 'CC0'), 'rights changed')
        check(len(usnm) == len(scientific) == 1 and re.fullmatch('EO[0-9]+(-DSP)?', usnm[0]))
        check(re.fullmatch('ark:/65665/m3[0-9a-f]{32}', ark))
        check(record.startswith('edanmdm:nmnheducation_'))
        out.append((usnm[0], match[1], scientific[0], family[0], record.split('_')[-1], ark, block))
    out.sort()
    check(len({row[5] for row in out}) == len(out) == len(set(row[:2] for row in out)) == 263)
    main = {row[0]:row[2:5] for row in out if row[1] == '001'}
    check(len(main) == len({v[2] for v in main.values()}) == 222)
    check(all(main.get(row[0]) == row[2:5] for row in out))
    return out


def parts(rows):
    reserved = {row[2] for row in rows if row[1] == 'Mask'}
    dev = {'Colias philodice','Siproeta stelenes'}
    dev.update(sorted(reserved - dev, key=lambda s: sha(s.encode()))[:4])
    check(len(reserved) == 30 and len(reserved-dev) == 25)
    return ['dev' if r[2] in dev else 'test' if r[2] in reserved else 'fit' for r in rows]


def catalog():
    rows = [tuple(line.split('\t')) for line in (HERE/'catalog.tsv').read_text().splitlines()]
    check(all(len(r) == 7 and re.fullmatch('ark:/65665/m3[0-9a-f]{32}',r[5]) and
              re.fullmatch('[0-9a-f]{2}',r[6]) for r in rows))
    check(len(rows) == len(set(r[5] for r in rows)) == 263)
    return rows


def read(url, cap, mime=None):
    for delay in (0, 4, 20, 65):
        time.sleep(delay + 0.15)
        try:
            with urllib.request.urlopen(url, timeout=45) as f:
                check(f.url.startswith('https://') and (not mime or f.info().get_content_type()==mime))
                raw = f.read(cap+1)
                check(0 < len(raw) <= cap, 'payload size')
                return raw
        except OSError:
            if delay == 65:
                raise


def confirm():
    def items():
        for i in range(256):
            key = f'{i:02x}'
            block = read(META+key+'.txt', 4<<20)
            for obj in map(json.loads,block.splitlines()):
                x = obj['content']
                fields = x['indexedStructured']
                if 'Lepidoptera' not in fields.get('tax_order',[]):
                    continue
                # Unrelated families can have external media without a local ID.
                family = fields.get('tax_family',[])
                if len(family)!=1 or family[0] not in FAMILIES:
                    continue
                d = x['descriptiveNonRepeating']
                usnm = [v['content'] for v in x['freetext'].get('identifier',[]) if v.get('label')=='USNM Number']
                for m in d.get('online_media',{}).get('media',[]):
                    if m.get('type') == 'Images':
                        yield (key,obj['url'],usnm,fields.get('tax_family',[]),fields.get('scientific_name',[]),
                               m['idsId'],m.get('usage',{}).get('access'),d.get('metadata_usage',{}).get('access'),m['id'])
    check(select(items()) == catalog(), 'catalog revision')
    print('Verified 256 metadata shards, matching CC0 media and record links',flush=True)


def decode(b):
    with Image.open(io.BytesIO(b)) as im:
        check(im.format == 'JPEG' and im.width in (159,160) and 60 <= im.height <= 180)
        return im.convert('RGB').resize((36,24),Image.Resampling.LANCZOS)


def images(folder, fetch=False):
    folder = Path(folder)
    if fetch:
        folder.mkdir(exist_ok=True, parents=True)
    hashes = (HERE/'files.sha256').read_text().splitlines()
    check(len(hashes) == 263)
    result = []
    for i, row in enumerate(catalog()):
        p = folder/(row[5].split('/')[-1]+'.jpg')
        if fetch and not p.exists():
            raw = read(IMAGE+row[5]+'&max_w=160',256000,'image/jpeg')
            check(sha(raw)==hashes[i], 'changed image '+row[5])
            p.write_bytes(raw)
        raw = p.read_bytes()
        check(sha(raw)==hashes[i], 'file mismatch '+p.name)
        result.append(decode(raw))
    return result


if __name__ == '__main__':
    if sys.argv[1:] == ['confirm']:
        confirm()
    else:
        check(len(sys.argv) == 2, 'specify cache directory')
        print('Verified images',len(images(sys.argv[1],True)))
