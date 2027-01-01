"""Separate invocations for fitting, development review and frozen evaluation."""
import hashlib
import json
from pathlib import Path
import sys

from reader import Cache, require, digest
from separation import prepared,read_assignment,indices as split


def write(path,obj):
    raw = json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n"
    with path.open("x") as f:
        f.write(raw)


def preflight(cache,folder,fresh):
    folder.mkdir(mode=0o700,exist_ok=False)
    check, labels = prepared(cache,fresh)
    write(folder/"parts-private.json",labels)
    write(folder/"screen.json",check)
    print("Screened case separation",check,flush=True)


def linked(path):
    return digest(path.read_bytes())


def run(stage,root,folder):
    cache = Cache(root)
    if stage in ("screen","fresh"):
        preflight(cache,folder,stage=="fresh")
        return
    if stage=="diagnostic":
        from transfer import diagnostic
        write(folder/"diagnostic.json",diagnostic(cache,folder))
        return
    labels = read_assignment(folder)
    require(stage in ("fit","development","test") and (folder/"screen.json").is_file(),"screen first")
    if stage=="test":
        require((folder/"pretest.json").is_file(), "development first")
        lock = json.loads((folder/"pretest.json").read_text())
        for k in ("development.json","fit.json","screen.json"):
            require(linked(folder/k)==lock[k],"pretest mismatch")
    from network import train, infer
    if stage=="fit":
        require(not (folder/"fit.json").exists(),"fit already present")
        write(folder/"fit.json",train(cache,folder,split(labels,0)))
        return
    from measure import assess
    from certificate import evaluate
    from recheck import audit
    indices = split(labels,1 if stage=="development" else 2)
    fit = json.loads((folder/"fit.json").read_text())
    preds,y = infer(cache,folder,fit,indices)
    cuts = None if stage=="development" else json.loads(
        (folder/"development.json").read_text())["models"]["flat"]["cuts"]
    report = assess(preds,y,cuts)
    from inference import grouped
    report["family"] = grouped(report,preds,y,[labels["family"][i] for i in indices])
    a,b = preds["flat"],preds["nested"]
    witness = {k:evaluate(a,b,y,swap_only=(k=="only_23")) for k in ("any_permutation","only_23")}
    report["verification"] = audit(a,b,y,report,witness)
    if stage=="test":
        import batches
        report["imports"] = batches.check(a,b,y)
    write(folder/(stage+".json"),report)
    if stage=="development":
        write(folder/"pretest.json",{k:linked(folder/k) for k in ("fit.json","development.json","screen.json")})
    print(stage,report["verification"],"model decision",report["change"]["adopt"],flush=True)


if __name__ == "__main__":
    run(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))

