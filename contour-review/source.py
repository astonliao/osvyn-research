import zipfile,re,io,subprocess,collections
URL='https://ndownloader.figshare.com/files/35013982'
N=590857635
def block(a,b):
    data=subprocess.check_output(['curl','-q','-fsSL','--max-time','35','--max-filesize',str(b-a),
                                  '--range',f'{a}-{b-1}',URL])
    if len(data)!=b-a:
        raise ValueError('source does not support ranges')
    return data
class Range(io.RawIOBase):
    def __init__(self):
        self.pos=0
        self.cached=[(N-2000000,block(N-2000000,N))]
    def seek(self,offset,whence=0):
        self.pos=[0,self.pos,N][whence]+offset
        return self.pos
    def seekable(self):return True
    def tell(self):return self.pos
    def read(self,n=-1):
        p=self.pos
        end=N if n<0 else min(N,p+n)
        for start,data in self.cached:
            if start<=p and end<=start+len(data):
                self.pos=end
                return data[p-start:end-start]
        raise ValueError('uncached region')

def profiles(dev):
    import pathlib,sys,random
    sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
    from contours import dice,gap,area,mask
    stream=Range()
    with zipfile.ZipFile(stream) as archive:
        members={}
        for info in archive.infolist():
            if 'expertssegmentations' not in info.filename.lower() or '__MACOSX' in info.filename:
                continue
            match=re.fullmatch(r'RET(\d{3})(OD|OS)_(cup|disc)_exp([12])\.txt',info.filename.split('/')[-1])
            if match:
                key=match.groups()
                if key in members or info.file_size>80000:
                    raise ValueError('ambiguous entry')
                members[key]=info
        if len(members)!=1952:
            raise ValueError('unexpected file count',len(members))
        start=min(e.header_offset for e in members.values())
        end=max(e.header_offset+e.compress_size+512 for e in members.values())
        if end-start>1200000:
            raise ValueError('layout changed')
        stream.cached.append((start,block(start,end)))
        ids=sorted({k[0] for k in members if (int(k[0])%5==0)==dev})
        rng=random.Random(617)
        rng.shuffle(ids)
        def outline(key):
            lines=archive.read(members[key]).decode('utf-8-sig').strip().splitlines()
            try:
                points=[tuple(map(float,row.replace(',',' ').split())) for row in lines if row.strip()]
            except ValueError:
                raise ValueError('unreadable contour') from None
            if any(len(p)!=2 for p in points):
                raise ValueError('coordinate pair expected')
            return points
        empty=0
        def eye(subject,side):
            nonlocal empty
            pts=[outline((subject,side,t,r)) for r in ('1','2') for t in ('cup','disc')]
            masks=list(map(mask,pts))
            empty+=sum(area(m)==0 for m in masks)
            if empty:
                raise ValueError('empty mask')
            c,d,x,y=masks
            return [round(v,6) for v in (dice(c,x),dice(d,y),gap(*pts))]
        pairs=[[eye(s,'OD'),eye(s,'OS')] for s in ids]
        return dict(pairs=pairs,empty=empty)


if __name__=='__main__':
    import sys,json
    try:
        print(json.dumps(profiles('--dev' in sys.argv),separators=(',',':')))
    except (KeyError,zipfile.BadZipFile,UnicodeError) as e:
        raise SystemExit('Invalid or incomplete source archive') from None
