"""Rebuild anonymous group profiles from the public NASA Exoplanet Archive."""
import subprocess,csv,io,collections,json,sys
URL='https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+kepid,kepoi_name,koi_pdisposition+from+q1_q17_dr25_koi&format=csv'
def profiles(dev):
    raw=subprocess.check_output(['curl','-q','-fsSL','--max-time','40','--max-filesize','900000',URL])
    hosts=collections.defaultdict(list)
    seen=set()
    for r in csv.DictReader(io.StringIO(raw.decode('utf-8'))):
        star=int(r['kepid'])
        if (star%10==0)!=dev:
            continue
        if r['kepoi_name'] in seen or r['koi_pdisposition'] not in ('CANDIDATE','FALSE POSITIVE'):
            raise ValueError('unexpected catalog row')
        seen.add(r['kepoi_name'])
        hosts[star].append(int(r['koi_pdisposition']=='CANDIDATE'))
    blocks=[collections.Counter() for _ in range(1 if dev else 24)]
    for star,values in hosts.items():
        blocks[(star//10)%len(blocks)][''.join(map(str,sorted(values)))]+=1
    return [dict(sorted(b.items())) for b in blocks]
if __name__=='__main__':
    print(json.dumps(profiles('--dev' in sys.argv),sort_keys=True))
