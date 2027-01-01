"""Small public sources only. Read text and annotations in memory, never execute downloads."""
import ast
import collections
import hashlib
import html
import json
import re
import subprocess
from pathlib import Path
from audit import require, unique, load

ROOT = Path(__file__).resolve().parent
PINS = load(ROOT / "revisions.json")
HF = "https://huggingface.co/"
RAW = "https://raw.githubusercontent.com/"
DOI = "10.5281/zenodo.8042115"
DATA = "https://zenodo.org/records/8042115"
BASE = RAW + "DIAGNijmegen/auc23-baseline/25acc2c039b4c4a77f9bfc1bc679ae7b8c41f143/universalclassifier/"
TASK = RAW + ("DIAGNijmegen/auc23-t2-algorithm-container-lung-nodule-ct-false-positive-reduction/"
              "775099ce0e2f484f89d523acb330d1f7b9e97481/task_config.json")


def download(url, sha=None, limit=2000000):
    proc = subprocess.run(["curl", "-qfsSL", "--proto", "=https", "--proto-redir", "=https",
                           "--retry", "2", "--retry-max-time", "180", "--max-time", "180", "--limit-rate", "1400k", "--max-filesize",
                           str(limit), url], capture_output=True)
    if proc.returncode or not proc.stdout:
        raise RuntimeError("Unavailable public source " + url + " (curl " + str(proc.returncode) + ")")
    raw = proc.stdout
    require(len(raw) <= limit and (sha is None or hashlib.sha256(raw).hexdigest() == sha),
            "length or hash mismatch")
    return raw


def read(raw):
    return json.loads(raw, object_pairs_hook=unique)


def description(raw):
    text = " ".join(html.unescape(re.sub("<[^>]+>", " ", raw)).split())
    pairs = re.findall(r"\b([01])\s*:\s*(Is (?:not )?a nodule)\b", text, re.I)
    table = dict(pairs)
    require(set(table) == {"0", "1"} and all(table[k] == v for k, v in pairs), "ambiguous description")
    return table


def lung():
    data = read(download("https://api.datacite.org/dois/" + DOI))["data"]["attributes"]
    require(data["doi"] == DOI and data["titles"][0]["title"] == "Lung nodule CT false positive reduction",
            "DOI identity changed")
    doi = description(" ".join(d["description"] for d in data["descriptions"]))
    page = download(DATA).decode()
    require(description(page) == doi, "catalog and deposit no longer agree")
    b = download(DATA + "/files/dataset.json?download=1",
                 "ea6e5e797b652709bdefcfdaf8ba9ee8a5d03772d7a85953b98d29fe4da27e36")
    require(hashlib.md5(b, usedforsecurity=False).hexdigest() in page, "file checksum absent")
    src = read(b)
    require(len(src["training"]) == src["numTraining"] and len(src["classification_labels"]) == 1,
            "source counts")
    require(all(type(x["Nodule"]) is int and x["Nodule"] in [0, 1] and set(x) == {"image", "Nodule"}
                for x in src["training"]), "unexpected fields")
    counts = collections.Counter(str(x["Nodule"]) for x in src["training"])
    labels = src["classification_labels"][0]
    require(labels["name"] == "Nodule" and labels["ordinal"] is False, "dictionary changed")
    loader = download(BASE + "training/dataloading/dataset_loading.py",
                      "49ddede95b380759feb63c702b535ce95a152af1e3386990eb6e936b76ac9330")
    exporter = download(BASE + "inference/predict_grand_challenge.py",
                        "5edb55d963c9d0241f95d095e673694f6e432cf235b0c8035466f3b3d3fbe8b7")
    require(b'metadata[c][label["name"]]' in loader.splitlines()[26] and
            b'else p[1]' in exporter.splitlines()[83], "reference code changed")
    port, = read(download(TASK, "e195e0c87456a5b11a8da589a0b91de5c1dba9e4c54e5da1601140094b7c8532"))["output_interfaces"]
    return doi, labels["values"], dict(counts), port


def git(repo, key, digest):
    return download(RAW + repo + "/" + PINS[repo] + "/" + key, digest).decode()


def objects():
    y = git("ultralytics/ultralytics", "ultralytics/cfg/datasets/coco.yaml",
            "38ed1eb122fad6eed8e18dcf8da56a4b26db9c2064be41530485e2644fae9f7f")
    compact = unique(re.findall(r"^  (\d+): ([^\n#]+)", y.split("names:\n", 1)[1], re.M))
    det = git("facebookresearch/detectron2", "detectron2/data/datasets/builtin_meta.py",
              "855baa3c4acdc58934bb969792d8e40c210b646049f6d1b5e305463b52df6eaa")
    assignments = [a for a in ast.parse(det).body if isinstance(a, ast.Assign)
                   and any(getattr(k, "id", None) == "COCO_CATEGORIES" for k in a.targets)]
    categories = ast.literal_eval(assignments[0].value)
    oracle = unique((str(a["id"]), a["name"]) for a in categories if a["isthing"] == 1)
    repo = "datasets/pcuenq/coco2017-instances"
    raw = download(HF + repo + "/resolve/" + PINS[repo] + "/instances_val2017.json",
                   "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f", 20000000)
    src = read(raw)
    sparse = unique((str(a["id"]), a["name"]) for a in src["categories"])
    ids = {a["id"] for a in src["images"]}
    instances = [(a["image_id"], str(a["category_id"])) for a in src["annotations"]]
    require(len(ids) == len(src["images"]) == 5000 and all(i in ids and j in sparse for i, j in instances),
            "incomplete COCO input")
    require(len(oracle) == len(sparse) == len(compact) == 80, "unexpected COCO dimensions")
    return compact, sparse, oracle, sorted(ids), instances


def language():
    repo = "datasets/nyu-mll/glue"
    card = download(HF + repo + "/raw/" + PINS[repo] + "/README.md",
                    "073f689c80fc6b3366d583eb570a05be2140b01ff2fdd706c416e14d0d2d5d5a").decode()
    for task, model in [("mnli", "facebook/bart-large-mnli"), ("mnli", "FacebookAI/roberta-large-mnli"),
                        ("sst2", "distilbert/distilbert-base-uncased-finetuned-sst-2-english"),
                        ("mrpc", "textattack/bert-base-uncased-MRPC")]:
        section = card.split("- config_name: " + task + "\n", 1)[1].split("\n- config_name:", 1)[0]
        labels = unique(re.findall(r"^          '(\d+)': ([^\n]+)", section, re.M))
        require(len(labels) == (3 if task == "mnli" else 2), "unrecognized GLUE header " + task)
        raw = download(HF + model + "/raw/" + PINS[model] + "/config.json")
        config = read(raw)
        yield task, model, labels, config.get("id2label"), config.get("label2id"), hashlib.sha256(raw).hexdigest()
