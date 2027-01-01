"""Velocity prediction and a deterministic implicit sampler. No downloaded models."""
from pathlib import Path
import json
import math
import hashlib

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from source import catalog, check, images, parts, sha

SEEDS = (197,461)
LEVELS = (.30,.60,.85)
STEPS = 3000


def dump(p,obj):
    p.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n')


def intake(cache):
    rows = catalog()
    split = parts(rows)
    data = np.stack([np.asarray(im) for im in images(cache)])
    x = data.reshape(len(data),-1).astype(np.float64)
    seen = {}
    for i, row in enumerate(rows):
        check(seen.setdefault(row[2],split[i]) == split[i])
    a = {name:[i for i,s in enumerate(split) if s==name] for name in ('fit','dev','test')}
    least = {}
    for left,right in [('fit','dev'),('fit','test'),('dev','test')]:
        y = x[a[right]]
        rms = min(float(np.sqrt(((x[i]-y)**2).mean(1)).min()) for i in a[left])
        check(rms>=3,'unresolved cross-partition similarity')
        least[left+'-'+right] = round(rms,8)
    info = dict(names=len(seen),distinct=len(set(sha(v.tobytes()) for v in data)),
                files={k:len(v) for k,v in a.items()},min_cross_rms=least,grid=sha(data.tobytes()))
    check(info['files']==dict(fit=149,dev=21,test=93))
    return rows, split, data, info


def configure():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


class Block(nn.Module):
    def __init__(self,cin,cout):
        super().__init__()
        self.first = nn.Conv2d(cin,cout,3,padding=1)
        self.time = nn.Linear(8,cout)
        self.second = nn.Sequential(nn.GroupNorm(4,cout), nn.SiLU(),
            nn.Conv2d(cout,cout,3,padding=1),nn.GroupNorm(4,cout),nn.SiLU())

    def forward(self,x,t):
        return self.second(self.first(x)+self.time(t)[:,:,None,None])


class Velocity(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b, self.c = Block(3,12), Block(12,20), Block(20,32)
        self.d, self.e = Block(52,20), Block(32,12)
        self.head = nn.Conv2d(12,3,3,padding=1)

    def forward(self,x,angle):
        u = angle.reshape(-1,1) * angle.new_tensor([1,2,4,8])
        t = torch.cat((u.cos(),u.sin()),1)
        a = self.a(x,t)
        b = self.b(F.avg_pool2d(a,2),t)
        c = self.c(F.avg_pool2d(b,2),t)
        d = self.d(torch.cat((b,F.interpolate(c,scale_factor=2)),1),t)
        return self.head(self.e(torch.cat((a,F.interpolate(d,scale_factor=2)),1),t))


def rotate(x,z,angle):
    return angle.cos()*x+angle.sin()*z, angle.cos()*z-angle.sin()*x


def img_tensor(data):
    return torch.from_numpy(data).permute(0,3,1,2).contiguous().float()/127.5-1


def grid(x):
    return ((x+1)*127.5).round().clamp(0,255).to(torch.uint8).permute(0,2,3,1).contiguous().numpy()


def fingerprint(net):
    h = hashlib.sha256()
    for name, value in net.state_dict().items():
        h.update(name.encode())
        h.update(value.numpy().tobytes())
    return h.hexdigest()


def fit(x,seed,folder):
    from copy import deepcopy
    check(len(x)==149)
    torch.manual_seed(seed)
    net = Velocity()
    avg = deepcopy(net).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0015)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=.00015)
    loss_log = []
    for i in range(STEPS):
        data = x[torch.randint(len(x),(12,))]
        theta = torch.rand(12,1,1,1)*(math.pi/2)
        noisy, target = rotate(data,torch.randn_like(data),theta)
        loss = (net(noisy,theta)-target).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        sched.step()
        with torch.no_grad():
            for p,q in zip(avg.parameters(),net.parameters()):
                p.lerp_(q,.01)
        loss_log.append(loss.item())
        if (i+1)%500==0:
            print('Seed', seed, 'update',i+1,'mean velocity MSE',round(sum(loss_log[-500:])/500,6),flush=True)
    np.savez(folder/f'{seed}.npz',**{k:v.numpy() for k,v in avg.state_dict().items()})
    return dict(seed=seed,parameters=sum(p.numel() for p in avg.parameters()),
                network=fingerprint(avg),trajectory=sha(np.asarray(loss_log,dtype='<f8').tobytes()),
                mse=[float(np.mean(loss_log[i:i+500])) for i in range(0,STEPS,500)])


def train(cache,folder):
    _,split,data,info = intake(cache)
    configure()
    folder.mkdir(parents=True,exist_ok=False)
    x = img_tensor(data[np.array(split)=='fit'])
    model = [fit(x,seed,folder) for seed in SEEDS]
    dump(folder/'fit.json',dict(models=model,screen=info))


def restore(folder,seed):
    net = Velocity().eval()
    with np.load(folder/f'{seed}.npz',allow_pickle=False) as data:
        net.load_state_dict({k:torch.from_numpy(v) for k,v in data.items()},strict=True)
    rec = json.loads((folder/'fit.json').read_text())['models'][SEEDS.index(seed)]
    check(rec['seed']==seed and rec['network']==fingerprint(net),'model mismatch')
    return net


@torch.no_grad()
def reverse(net,noisy,fraction):
    angle = math.pi*.5*fraction
    delta = angle/32
    x = noisy
    for i in range(32,0,-1):
        v = net(x,x.new_full((len(x),1,1,1),i*delta))
        x = x*math.cos(delta)-v*math.sin(delta)
    check(bool(torch.isfinite(x).all()),'invalid sample')
    return x


def generate(folder,phase,views):
    check(phase in ('dev','test'))
    configure()
    x = img_tensor(views)
    unconditional = []
    edits = []
    for seed in SEEDS:
        net = restore(folder,seed)
        rng = torch.Generator().manual_seed(seed+1100)
        unconditional.extend(grid(reverse(net,torch.randn(16,3,24,36,generator=rng),1)) for _ in range(2))
        rng.manual_seed(seed+(10000 if phase=='dev' else 20000))
        for f in LEVELS:
            for repeat in range(4):
                noisy,_ = rotate(x,torch.randn(x.shape,generator=rng),x.new_tensor(f*math.pi/2))
                edits.append(grid(reverse(net,noisy,f)))
    return np.concatenate(edits),np.concatenate(unconditional)


if __name__=='__main__':
    import sys
    if sys.argv[1]=='screen':
        print(json.dumps(intake(sys.argv[2])[-1],sort_keys=True))
    elif sys.argv[1]=='train':
        train(sys.argv[2],Path(sys.argv[3]))
    else:
        raise SystemExit(2)
