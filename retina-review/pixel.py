"""Image-only warning signals. They never enter segmentation training, inference or review ranking."""
import io
import numpy as np
from PIL import Image,ImageFilter


def jpeg(a):
    stream = io.BytesIO()
    Image.fromarray(a).save(stream,'JPEG',quality=80)
    with Image.open(stream) as im:
        return np.array(im)


def score(a):
    # Local blue-green and magenta excursions from the surrounding background.
    channels = np.asarray(a,dtype=np.int16)
    r,g,b = channels.transpose(2,0,1)
    bg = b-g
    mg = np.minimum(r,b)-g
    sm = np.array(Image.fromarray(a).filter(ImageFilter.BoxBlur(5)),dtype=np.int16)
    sr,sg,sb = sm.transpose(2,0,1)
    change = mg-(np.minimum(sr,sb)-sg)
    inside = (sr>65)&(sg>18)&(r>48)&(g>15)
    x = np.where(inside,change,0).ravel()
    top = np.partition(x,-40)[-40:]
    return dict(purple=int(((mg>18)&inside).sum()),blue=int(((bg>14)&inside).sum()),
                local=int(((change>32)&inside).sum()),strength=float(top.mean()),
                clustered=int(((mg>0)&(change>20)&inside).sum()),
                rare=int(((mg>8)&(change>9)&inside).sum()))


def features(x):
    return [score(x),score(jpeg(x))]
