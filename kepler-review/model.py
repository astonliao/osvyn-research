"""CPU training and inference. Explicitly no access to TCE metadata at model input."""
from hashlib import sha256
import time
import numpy as np
import torch
from torch import nn
from data import LABELS, read

SEEDS = (19, 47, 83)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)


def inventory(cache):
    keys = {split: list(read(cache, split, True)) for split in ('train','val','test')}
    all_keys = sum(keys.values(), [])
    if len(set(all_keys)) != len(all_keys):
        raise ValueError('Repeated event ID')
    stars = {s: {x for x,_ in rows} for s, rows in keys.items()}
    overlaps = {}
    for a,b in [('train','val'),('train','test'),('val','test')]:
        overlaps[a+'_'+b] = [len(stars[a]&stars[b]),
                             sum(x in stars[a] for x,_ in keys[b])]
    stats = dict(rows={s:len(r) for s,r in keys.items()},
                 stars={s:len(r) for s,r in stars.items()}, overlap=overlaps)
    return stars, stats


def features(g,l):
    # Take the deepest value from each five-bin group, preserving symmetry.
    if g.shape != (2001,) or l.shape != (201,) or not (np.isfinite(g).all() and np.isfinite(l).all()):
        raise ValueError('Expected finite, folded 2001 + 201 inputs')
    a = np.r_[g[:1000].reshape(200,5).min(1),g[1000],g[1001:].reshape(200,5).min(1)]
    return np.concatenate((a,l)).clip(-4,4).astype(np.float32)


class Dataset:
    def __init__(self, cache, split, exclude):
        ids, labels, xs = [], [], []
        self.unknown = self.removed = 0
        for key, tag, g, l, _ in read(cache, split):
            if key[0] in exclude:
                self.removed += 1
                continue
            if tag == 'UNK':
                self.unknown += 1
                continue
            ids.append(key)
            xs.append(features(g,l))
            labels.append(LABELS.index(tag))
        self.ids = np.array(ids, dtype=np.int64)
        self.x = torch.tensor(np.stack(xs))
        self.types = np.array(labels)
        self.y = torch.tensor(self.types == 2, dtype=torch.float32)
        self.fingerprints = {sha256(a.tobytes()).digest() for a in self.x.numpy()}

    def summary(self):
        return dict(n=len(self.ids), stars=len(set(self.ids[:,0])),
                    unknown=self.unknown, removed=self.removed,
                    labels={v:int(sum(self.types==i)) for i,v in enumerate(LABELS)})


def independent(a, b):
    if set(a.ids[:,0]) & set(b.ids[:,0]):
        raise ValueError('Shared star')
    if a.fingerprints & b.fingerprints:
        raise ValueError('Shared curve representation')


def branch(width):
    parts = []
    c = 1
    for h, k in ((8,7),(16,5),(24,5),(32,3)):
        parts.extend([nn.Conv1d(c,h,k,padding=k//2), nn.ReLU(), nn.MaxPool1d(3,2,1)])
        c = h
    return nn.Sequential(*parts, nn.AdaptiveAvgPool1d(width), nn.Flatten())


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.wide = branch(12)
        self.narrow = branch(8)
        self.head = nn.Sequential(nn.Linear(640,64),nn.ReLU(),nn.Dropout(0.15),nn.Linear(64,1))

    def forward(self,x):
        return self.head(torch.cat((self.wide(x[:,:401].unsqueeze(1)),
                                    self.narrow(x[:,401:].unsqueeze(1))),1)).flatten()


def flip(x):
    return torch.cat([x[:,:401].flip(1), x[:,401:].flip(1)],dim=1)


def fit(d,seed,indices=None):
    start = time.perf_counter()
    torch.manual_seed(seed)
    net = Net()
    opt = torch.optim.AdamW(net.parameters(),lr=.002,foreach=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=10)
    criterion = nn.BCEWithLogitsLoss()
    base = torch.arange(len(d.y)) if indices is None else torch.as_tensor(indices)
    losses = []
    for epoch in range(10):
        total = 0.
        for idx in base[torch.randperm(len(base))].split(128):
            x = d.x[idx]
            x = torch.where(torch.rand(len(x),1)<.5,flip(x),x)
            opt.zero_grad(set_to_none=True)
            loss = criterion(net(x),d.y[idx])
            if not torch.isfinite(loss):
                raise ValueError('Non-finite loss')
            loss.backward()
            opt.step()
            total += float(loss.detach())*len(idx)
        sched.step()
        losses.append(round(total/len(base),6))
        print('seed',seed,'epoch',epoch+1,'loss',losses[-1],flush=True)
    return net.eval(),dict(parameters=sum(p.numel() for p in net.parameters()),
                           seconds=round(time.perf_counter()-start,3), loss=losses)


@torch.inference_mode()
def predict(net,x):
    p = torch.cat([(net(a).sigmoid()+net(flip(a)).sigmoid())/2 for a in x.split(128)])
    return p.numpy().astype(float)


def save_net(net, path):
    np.savez(path, **{k: v.detach().numpy() for k,v in net.state_dict().items()})


def load_net(path):
    net = Net()
    with np.load(path, allow_pickle=False) as saved:
        net.load_state_dict({k:torch.from_numpy(saved[k]) for k in saved.files})
    return net.eval()
