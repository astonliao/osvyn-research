"""Compare every private field by digest while publishing only aggregates."""
import hashlib
import json


def view(stage, raw):
    doc = json.loads(raw)
    if stage in ("development","test","diagnostic"):
        parent,key = (doc,"largest_loss") if stage=="diagnostic" else (doc["change"],"worst")
        changed = parent.pop(key)["change"]
        parent["minimum_paired_change"] = changed
        doc["full_private_report_sha256"] = hashlib.sha256(raw).hexdigest()
    return doc


def check(stage,path,expected):
    if view(stage,path.read_bytes()) != json.loads(expected.read_bytes()):
        raise ValueError(stage+" differs from the locked run. Inspect platform, versions and inputs.")
