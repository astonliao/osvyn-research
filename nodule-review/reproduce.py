"""Full study and supplementary robustness check. Use a fresh, private output directory."""
import argparse
from pathlib import Path
from run import rerun,compare
from diagnose import review
from viewer import PAGE,collect

if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--source',type=Path,help='reuse verified data blocks from previous output/source')
    args = p.parse_args()
    root = args.output.resolve()
    src = args.source.resolve() if args.source else root/'source'
    rerun(root,src)
    review(src,root/'models',root/'diagnosis.json')
    compare(root/'diagnosis.json')
    page = root/'inspect.html'
    # The viewer uses only summary reports that just matched the fresh replay.
    page.write_text(PAGE.replace('__DATA__',collect(Path(__file__).resolve().parent)))
    compare(page)
    print('Complete including the retrospective stress test and offline viewer.')

