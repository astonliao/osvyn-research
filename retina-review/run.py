"""Recreate the experiment offline from a verified cache, or fetch the source once."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import archive
import pipeline


def main(directory,source):
    os.umask(0o077)
    root = Path(__file__).resolve().parent
    pipeline.check_environment()
    if directory.exists():
        raise ValueError('Use an unused private destination')
    for name in ('test.py','test_pipeline.py','test_network.py'):
        subprocess.run([sys.executable,'-B',str(root/name)],check=True)
    directory.mkdir(parents=True)
    if source is None:
        source = directory/'cache'
        if archive.ingest(source)!=pipeline.read(root/'sources.json'):
            raise ValueError('Archive identity or decoder output differs')
    target = directory/'evaluation'
    development = pipeline.develop(source,target)
    test = pipeline.challenge(source,target)
    if dict(development=development,test=test)!=pipeline.read(root/'reference.json'):
        raise ValueError('Study outputs differ. Check source version, processor and numerical environment.')
    print('Full aggregate replay matched, including failed criteria.')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,default=Path('replay'))
    p.add_argument('--cache',type=Path,help='A local PAPILA cache made by this reader')
    args = p.parse_args()
    main(args.directory,args.cache)
