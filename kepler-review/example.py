"""Offline CLI acceptance example with synthetic fixtures. No research evidence here."""
from pathlib import Path
import tempfile
from route import route


def run():
    with tempfile.TemporaryDirectory() as d:
        a,b,c,out = [Path(d,name+'.csv') for name in ('train','calibration','batch','route')]
        a.write_text('group\nsourceA\n')
        b.write_text('group,event,score,label\n'+''.join(f'cal{i},1,0.01,0\n' for i in range(220)))
        c.write_text('group,event,score\nsourceA,2,0.91\n')
        try:
            route(a,b,c,out)
        except ValueError as e:
            if 'Shared source' not in str(e):
                raise
            print('Blocked a different event from a training source.')
        else:
            raise RuntimeError('Missed contamination')
        c.write_text('group,event,score\nnew1,1,0.01\nnew2,1,0.03\nnew2,2,0.95\n')
        receipt = route(a,b,c,out)
        if receipt['review']!=1 or receipt['incoming_groups']!=2:
            raise RuntimeError('Expected one review')
        print(out.read_text().strip())


if __name__=='__main__':
    run()
