"""Same sampled images, initialization, steps and compute graph for two training objectives."""
import hashlib
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from reader import require, SHAPE

SEEDS = (17,53)
ARMS = ("flat","nested")
BATCH = 32


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                         nn.GroupNorm(4, cout), nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                         nn.GroupNorm(4, cout), nn.SiLU())


class Segment(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b, self.c = block(4,8), block(8,16), block(16,24)
        self.d, self.e = block(40,16), block(24,8)
        self.head = nn.Conv2d(8,4,1)

    def forward(self, x):
        def up(a,b):
            return torch.cat((a,F.interpolate(b,scale_factor=2,mode="bilinear",align_corners=False)),dim=1)
        a = self.a(x)
        b = self.b(F.avg_pool2d(a,2))
        c = self.c(F.avg_pool2d(b,2))
        return self.head(self.e(up(a,self.d(up(b,c)))))


def nested(x):
    return torch.stack([x[:,0]+x[:,1]+x[:,2], x[:,1]+x[:,2], x[:,2]],dim=1)


def soft(p, y):
    def total(a):
        return a.sum((0,2,3))
    return 1-((2*total(p*y)+1)/(total(p)+total(y)+1)).mean()


def objective(logits, target, weight, treatment):
    p = logits.softmax(1)[:,1:]
    y = F.one_hot(target,4).permute(0,3,1,2)[:,1:].float()
    flat_loss = soft(p,y)
    nested_loss = soft(nested(p),nested(y))
    return F.cross_entropy(logits,target,weight=weight)+(1-treatment)*flat_loss+treatment*nested_loss


def fingerprint(net):
    h = hashlib.sha256()
    for key, value in net.state_dict().items():
        h.update(key.encode())
        h.update(value.detach().numpy().tobytes())
    return h.hexdigest()


def save(net, path):
    np.savez(path, **{k: v.detach().numpy() for k, v in net.state_dict().items()})


def restore(path, expected):
    model = Segment()
    with np.load(path, allow_pickle=False) as rows:
        model.load_state_dict({k: torch.from_numpy(v) for k, v in rows.items()})
    require(fingerprint(model) == expected, "changed weights")
    return model.eval()


def schedule(size, seed):
    require(size % BATCH == 0, "incomplete batch")
    rng = np.random.default_rng(seed)
    for _ in range(10):
        yield [(idx,int(rng.integers(2))) for idx in rng.permutation(size).reshape(-1,BATCH)]


def fit(x, y, weights, arm, seed, out):
    setup()
    torch.manual_seed(seed)
    model = Segment()
    start = fingerprint(model)
    opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01,foreach=False)
    w = torch.tensor(weights,dtype=torch.float32)
    history = []
    path = hashlib.sha256()
    for epoch,batches in enumerate(schedule(len(x),seed),1):
        losses = []
        for indices,flip in batches:
            path.update(indices.astype("<u4").tobytes()+bytes([flip]))
            a = torch.from_numpy(x[indices]).float()/255
            b = torch.from_numpy(y[indices]).long()
            if flip:
                a,b = a.flip(-1),b.flip(-1)
            opt.zero_grad(set_to_none=True)
            loss = objective(model(a),b,w,int(arm=="nested"))
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        require(np.isfinite(losses).all(), "invalid fit")
        history.append(float(np.mean(losses)))
        print(arm, seed, epoch, round(history[-1],6), flush=True)
    save(model, out/f"{arm}-{seed}.npz")
    return dict(initial=start,final=fingerprint(model),losses=history,batches=path.hexdigest(),
                updates=10*len(batches),parameters=sum(p.numel() for p in model.parameters()))


def train(cache, out, indices):
    require(len(indices)==len(set(indices))==256,"invalid fit cohort")
    x = np.empty((256,SHAPE[0],4,*SHAPE[1:]),dtype="u1")
    y = np.empty((256,*SHAPE),dtype="u1")
    for j,i in enumerate(indices):
        x[j] = cache.get(i,"x").transpose(1,0,2,3)
        y[j] = cache.get(i,"y")
    counts = sum(np.bincount(t.ravel(),minlength=4) for t in y)
    require(len(counts)==4 and counts.min()>0, "missing fit class")
    weights = np.sqrt(counts.sum()/(4*counts)).tolist()
    runs = {}
    for seed in SEEDS:
        for arm in ARMS:
            runs[f"{arm}-{seed}"] = fit(x.reshape(-1,4,*SHAPE[1:]), y.reshape(-1,*SHAPE[1:]),
                                        weights,arm,seed,out)
        for key in ("initial","batches","parameters","updates"):
            require(len({runs[f"{a}-{seed}"][key] for a in ARMS})==1, "unpaired fits")
    return dict(counts=counts.tolist(), weights=weights, runs=runs)


@torch.no_grad()
def infer(cache, folder, lock, indices):
    setup()
    nets = {k:restore(folder/(k+".npz"),v["final"]) for k,v in lock["runs"].items()}
    preds = {k:np.empty((len(indices),*SHAPE),dtype="u1") for k in (*nets,*ARMS)}
    y = np.empty((len(indices),*SHAPE),dtype="u1")
    for j,i in enumerate(indices):
        y[j] = cache.get(i,"y")
        x = torch.from_numpy(cache.get(i,"x").transpose(1,0,2,3).copy()).float()/255
        for arm in ARMS:
            p = []
            for seed in SEEDS:
                key = f"{arm}-{seed}"
                prob = nets[key](x).softmax(1)
                require(torch.isfinite(prob).all().item(),"nonfinite output")
                preds[key][j] = prob.argmax(1).numpy()
                p.append(prob)
            preds[arm][j] = (p[0]+p[1]).argmax(1).numpy()
    preds["empty"] = np.zeros_like(y)
    return preds,y
