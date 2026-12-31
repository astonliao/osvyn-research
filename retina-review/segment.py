"""Small CPU encoder-decoder. Learning reads clean originals and the two sets of reference masks."""
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import measure

SEEDS = (41,79)
EPOCHS = 32
BATCH = 8


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def pair(cin,cout):
    return nn.Sequential(nn.Conv2d(cin,cout,3,padding=1,bias=False),nn.GroupNorm(4,cout),nn.SiLU(),
                         nn.Conv2d(cout,cout,3,padding=1,bias=False),nn.GroupNorm(4,cout),nn.SiLU())


class Segmenter(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.ModuleList([pair(5,8),pair(8,16),pair(16,24),pair(24,40)])
        self.up = nn.ModuleList([pair(40+24,24),pair(24+16,16),pair(16+8,8)])
        self.final = nn.Conv2d(8,2,1)

    def forward(self,x):
        n,_,h,w = x.shape
        r,c = torch.meshgrid(torch.linspace(-1,1,h),torch.linspace(-1,1,w),indexing='ij')
        grid = torch.stack((r,c)).expand(n,-1,-1,-1)
        x = torch.cat((x,grid),dim=1)
        history = []
        for i,layer in enumerate(self.down):
            if i:
                x = F.max_pool2d(x,2)
            x = layer(x)
            history.append(x)
        for layer,skip in zip(self.up,reversed(history[:-1])):
            x = F.interpolate(x,scale_factor=2,mode='bilinear',align_corners=False)
            x = layer(torch.cat([x,skip],dim=1))
        return self.final(x)


def original(root,key):
    return measure.image(root/(key+'.raw'))


def reduce_rgb(a):
    x = torch.from_numpy(a).permute(0,3,1,2).float()/255
    x = F.avg_pool2d(x,2)
    # Standardize each channel using only that image.
    x = (x-x.mean((2,3),keepdim=True))/x.std((2,3),keepdim=True).clamp_min(.05)
    return F.pad(x,(3,4,3,4))


def pack(root):
    keys = measure.ids(root,'fit')
    images = torch.empty((len(keys),3,128,168),dtype=torch.float32)
    targets = torch.empty((len(keys),2,128,168),dtype=torch.float32)
    average = np.zeros((2,measure.H,measure.W),np.float64)
    for i,key in enumerate(keys):
        images[i] = reduce_rgb(original(root,key)[None])[0]
        target = measure.references(root,key).mean(axis=0)
        average += target
        targets[i] = F.pad(F.avg_pool2d(torch.tensor(target,dtype=torch.float32),2),(3,4,3,4))
    return images,targets,average/len(keys)


def transform(x,y):
    n = len(x)
    p = torch.zeros((n,2,3))
    scale = .9+.2*torch.rand(n)
    p[:,0,0] = torch.where(torch.rand(n)<.5,-scale,scale)
    p[:,1,1] = scale
    p[:,:,2] = .15*torch.rand(n,2)-.075
    where = F.affine_grid(p,x.shape,align_corners=False)
    z = F.grid_sample(torch.cat([x,y],1),where,align_corners=False)
    return z[:,:3]*(.85+.30*torch.rand(n,3,1,1))+.2*torch.rand(n,3,1,1)-.1,z[:,3:]


def objective(logits,y):
    p = torch.sigmoid(logits)
    overlap = (2*(p*y).sum((2,3))+1)/((p+y).sum((2,3))+1)
    pixel = F.binary_cross_entropy_with_logits(logits,y,pos_weight=torch.tensor([6.,20.])[:,None,None])
    return 1-overlap.mean()+.7*pixel


def fit(images,targets,seed,epochs=EPOCHS):
    torch.manual_seed(seed)
    model = Segmenter()
    opt = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0001)
    history = []
    for epoch in range(epochs):
        model.train()
        losses = []
        for ids in torch.randperm(len(images)).split(BATCH):
            x,y = transform(images[ids],targets[ids])
            opt.zero_grad(set_to_none=True)
            loss = objective(model(x),y)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite optimization state')
            loss.backward()
            opt.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
        print('Seed',seed,'epoch',epoch+1,'objective',round(history[-1],6),flush=True)
        schedule.step()
    return model.eval(),history


@torch.no_grad()
def predict(model,images):
    x = reduce_rgb(images)
    z = model.eval()(x)[:,:,3:-4,3:-4]
    return F.interpolate(z,size=(measure.H,measure.W),mode='bilinear',align_corners=False).sigmoid().numpy()


def save(model,path):
    np.savez(path,**{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})


def load(path):
    model = Segmenter()
    with np.load(path,allow_pickle=False) as d:
        model.load_state_dict({k:torch.from_numpy(d[k]) for k in d.files},strict=True)
    return model.eval()
