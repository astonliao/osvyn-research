"""Equal-budget three-arm comparison trained only from Curiosity crowd annotations."""
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from source import require

SEEDS = (31, 97)
ARMS = ("global", "frame", "local")


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def paired(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                         nn.GroupNorm(4, cout), nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                         nn.GroupNorm(4, cout), nn.SiLU())


class Terrain(nn.Module):
    def __init__(self):
        super().__init__()
        self.lower = nn.ModuleList([paired(2, 8), paired(8, 16), paired(16, 24), paired(24, 32)])
        self.upper = nn.ModuleList([paired(56, 24), paired(40, 16), paired(24, 8)])
        self.head = nn.Conv2d(8, 4, 1)

    def forward(self, x):
        skips = []
        for i, layer in enumerate(self.lower):
            x = layer(F.avg_pool2d(x, 2) if i else x)
            skips.append(x)
        for layer, skip in zip(self.upper, reversed(skips[:-1])):
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = layer(torch.cat([skip, x], dim=1))
        return self.head(x)


def channels(gray, arm, stats):
    require(arm in ARMS and gray.dtype == np.uint8 and gray.ndim == 3, "invalid inputs")
    x = torch.from_numpy(gray).float().unsqueeze(1)/255
    if arm == "global":
        y = (x-stats[0])/max(0.02, stats[1])
    else:
        std, mean = torch.std_mean(x, dim=(2, 3), keepdim=True, unbiased=False)
        y = (x-mean)/std.clamp_min(.02)
    other = y
    if arm == "local":
        smooth = lambda z: F.avg_pool2d(z, 9, 1, 4, count_include_pad=False)
        center = smooth(x)
        other = (x-center) / (smooth(x*x)-center*center).clamp_min(.0004).sqrt()
    return torch.cat([y, other], dim=1)


def fingerprint(net):
    h = hashlib.sha256()
    for key, value in net.state_dict().items():
        h.update(key.encode())
        h.update(value.detach().numpy().tobytes())
    return h.hexdigest()


def save(net, path):
    np.savez(path, **{k: v.detach().numpy() for k, v in net.state_dict().items()})


def restore(path, expected):
    model = Terrain()
    with np.load(path, allow_pickle=False) as rows:
        model.load_state_dict({k: torch.from_numpy(v) for k, v in rows.items()})
    require(fingerprint(model) == expected, "changed weights")
    return model


def fit(arm, seed, out, gray, labels, stats, weights):
    torch.manual_seed(seed)
    net = Terrain()
    initial = fingerprint(net)
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.01, foreach=False)
    x = channels(gray, arm, stats)
    y = torch.from_numpy(labels).long()
    w = torch.tensor(weights, dtype=torch.float32)
    rng = np.random.default_rng(seed)
    history = []
    require(len(x) % 8 == 0, "incomplete batch")
    for epoch in range(12):
        losses = []
        net.train()
        for ii in rng.permutation(len(x)).reshape(-1, 8):
            a, b = x[ii], y[ii]
            if rng.integers(2):
                a, b = a.flip(-1), b.flip(-1)
            opt.zero_grad(set_to_none=True)
            logits = net(a)
            loss = F.cross_entropy(logits, b, weight=w, ignore_index=255)
            require(bool(torch.isfinite(loss)), "invalid loss or all void")
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        history.append(float(np.mean(losses)))
        print("Epoch", arm, seed, epoch+1, history[-1], flush=True)
    name = f"{arm}-{seed}.npz"
    save(net, out / name)
    require(fingerprint(restore(out / name, fingerprint(net))) == fingerprint(net), "reload")
    return dict(initial=initial, final=fingerprint(net), loss=history,
                parameters=sum(p.numel() for p in net.parameters()))


@torch.no_grad()
def infer(net, inputs):
    net.eval()
    return np.concatenate([net(z).softmax(dim=1).numpy() for z in inputs.split(8)])


def predictions(folder, report, images):
    out = {"constant": np.full_like(images, report["majority"])}
    for arm in ARMS:
        x = channels(images, arm, report["stats"])
        probs = []
        for seed in SEEDS:
            key = f"{arm}-{seed}"
            net = restore(folder/(key + ".npz"), report["runs"][key]["final"])
            p = infer(net, x)
            out[key] = p.argmax(axis=1).astype("u1")
            probs.append(p)
        out[arm] = (probs[0]+probs[1]).argmax(axis=1).astype("u1")
    return out


def train(folder, images, labels):
    setup()
    counts = np.bincount(labels[labels != 255], minlength=4)
    require(len(counts) == 4 and counts.min() > 0, "missing training class")
    stats = [float(images.mean()/255), float(images.std()/255)]
    weights = np.sqrt(counts.sum() / (4 * counts)).tolist()
    runs = {f"{a}-{s}": fit(a, s, folder, images, labels, stats, weights) for a in ARMS for s in SEEDS}
    require(len({r["parameters"] for r in runs.values()}) == 1, "unequal sizes")
    require(all(len({runs[f"{a}-{s}"]["initial"] for a in ARMS}) == 1 for s in SEEDS), "unequal starts")
    return dict(majority=int(counts.argmax()), counts=counts.tolist(), stats=stats, weights=weights, runs=runs)
