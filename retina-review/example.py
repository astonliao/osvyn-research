"""Offline intake demonstration. The images and example list exist only inside a private temporary folder."""
import argparse
from pathlib import Path
import tempfile
from PIL import Image

import intake
import measure


def example(cache):
    allowed = intake.approved(cache)
    # The two eyes share one person. A third eye comes from a different development pair.
    eyes = measure.ids(cache,'development')
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        manifest = root/'selection.csv'
        for i,name in enumerate(['one.png','two.jpeg','three.png']):
            with Image.open(cache/(eyes[i]+'.raw')) as img:
                if i==1:
                    img.save(root/name,'JPEG',quality=80)
                else:
                    img.save(root/name,'PNG')
        for other in ('test','train'):
            manifest.write_text(f'file,partition\none.png,train\ntwo.jpeg,{other}\nthree.png,test\n')
            result = intake.audit(manifest,allowed)
            if result['passed']!=(other=='train') or result['people_crossing']!=int(other=='test'):
                raise ValueError('Unexpected intake decision')
            print('Allowed' if result['passed'] else 'Held',result)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('cache',type=Path)
    example(cli.parse_args().cache)
