"""A training-only linear forecaster, prequential surprise scores and a delayed peak notifier."""
import math
import numpy as np

BASE = ('lstm105','lstm8','autoregression','persistence','level')
WIDTH = 8


def fit(train):
    a = np.asarray(train,dtype=float)
    if a.ndim!=1 or len(a)<25 or not np.isfinite(a).all():
        raise ValueError('Invalid training series')
    mean = a.mean()
    blocks = np.lib.stride_tricks.sliding_window_view(a-mean,13)
    design = np.ascontiguousarray(blocks[:,:-1])
    reg = .001*len(design)*max(float(a.var()),.0001)
    gram = np.einsum('ni,nj->ij',design,design)
    rhs = np.einsum('ni,n->i',design,blocks[:,-1])
    coefficients = np.linalg.solve(gram+reg*np.eye(12),rhs)
    if not np.isfinite(coefficients).all():
        raise ValueError('Invalid fitted weights')
    scale = max(.01,float(np.mean(np.abs(np.diff(a)))))
    return mean,coefficients,scale,max(.01,float(a.std()))


def ew(values,span,initial=0.):
    alpha = 2./(span+1)
    current,out = initial,[]
    for v in values:
        current += alpha*(float(v)-current)
        out.append(current)
    return np.asarray(out)


def normalizer(errors):
    # Score against the background known *before* the current sample.
    level,prior = 1.,[]
    for v in errors:
        prior.append(level)
        level = max(.1,level+2/257*(min(float(v),5*level)-level))
    return np.asarray(prior)


def scores(train,test,forecast,spans):
    if len(forecast)!=len(test)-260 or len(forecast)<1:
        raise ValueError('Forecast alignment')
    mean,weights,scale,sd = fit(train)
    vals = np.asarray(test,dtype=float)
    q = np.asarray(forecast,dtype=float)
    if not np.isfinite(vals).all() or not np.isfinite(q).all():
        raise ValueError('Missing or invalid input')
    lagged = np.lib.stride_tricks.sliding_window_view(vals[238:-10],13)
    actual = vals[250:-10]
    ar = np.einsum('ni,i->n',lagged[:,:12]-mean,weights)+mean
    err = np.abs(np.stack([q-actual,ar-actual,vals[249:-11]-actual]))/scale
    background = np.stack([normalizer(v) for v in err])
    fast = [ew(row,8) for row in err]
    result = dict(lstm105=ew(err[0],105),lstm8=fast[0],autoregression=fast[1],
                  persistence=fast[2],level=ew(np.abs(actual-mean)/sd,8))
    for span in spans:
        evidence = np.stack(fast if span==8 else [ew(row,span) for row in err])/background
        result['median'+str(span)] = np.median(evidence,axis=0)
        result['maximum'+str(span)] = np.max(evidence,axis=0)
        result['average'+str(span)] = np.mean(evidence,axis=0)
    return result


def peaks(x,width=WIDTH):
    """The rightmost sample used for peak i is i+width. Buffer exactly that long."""
    a = np.asarray(x,dtype=float)
    if width<1 or a.ndim!=1 or not np.isfinite(a).all():
        raise ValueError('Invalid peak input')
    if len(a)<2*width+1:
        return np.empty(0,dtype=int)
    windows = np.lib.stride_tricks.sliding_window_view(a,2*width+1)
    return np.flatnonzero(windows.argmax(axis=1)==width)+width


def packets(x,channel):
    where = peaks(x)
    ticks = where+250
    return np.column_stack((x[where],np.full(len(where),channel),ticks,ticks+WIDTH))


def ordered(blocks):
    a = np.concatenate(blocks)
    return a[np.lexsort((a[:,2],a[:,1],-a[:,0]))]


def label_pages(pages,channels,optimistic=False):
    """Map a sorted alert list to event IDs. The detector has no access to this function."""
    ids = np.full(len(pages),-1,dtype=int)
    onset = []
    for index,(_,_,events) in enumerate(channels):
        row = pages[:,1]==index
        for start,end in events:
            hit = row & (pages[:,2]>=start) & (pages[:,2 if optimistic else 3]<=end)
            if (ids[hit]>=0).any():
                raise ValueError('Overlapping reference events')
            ids[hit] = len(onset)
            onset.append(start)
    return ids,np.asarray(onset,dtype=int)


def boundary(ids,target):
    if target<1:
        raise ValueError('Invalid recall target')
    seen = set()
    for i,k in enumerate(ids):
        if k>=0:
            seen.add(int(k))
        if len(seen)==target:
            return i+1
    return None


def account(pages,ids,onsets,channels,minutes,optimistic=False):
    """One page earns credit for one event. Repeated pages never add coverage."""
    k = len(channels)
    summary = np.zeros((k,7),dtype=np.int64)
    summary[:,0] = [z[1]-260 for z in channels]
    summary[:,1] = [len(z[2]) for z in channels]
    delays = {}
    for (_,channel,peak,notice),event in zip(pages,ids):
        j = int(channel)
        if event<0:
            summary[j,2] += 1
        else:
            wait = int((peak if optimistic else notice)-onsets[event])
            if wait<0:
                raise ValueError('Negative delay')
            if event not in delays:
                summary[j,3] += 1
                summary[j,5] += wait
            else:
                summary[j,4] += 1
                summary[j,5] += min(0,wait-delays[event])
            delays[int(event)] = min(delays.get(event,wait),wait)
    summary[:,6] = summary[:,2]+summary[:,4]
    exposure,events,false,hits,repeat,total,unmatched = summary.sum(0).tolist()
    if hits+repeat+false!=len(pages) or hits!=len(delays):
        raise ValueError('Inconsistent page ledger')
    seq = sorted(delays.values())
    result = dict(pages=len(pages),false=false,repeats=repeat,unmatched=unmatched,hits=hits,
                  events=events,exposure=exposure,recall=hits/events if events else None,
                  mean_delay=total/hits if hits else None,
                  median_delay=float(np.median(seq)) if seq else None,
                  p90_delay=seq[math.ceil(.9*hits)-1] if seq else None)
    if minutes:
        result.update(false_per_day=1440*false/exposure,unmatched_per_day=1440*unmatched/exposure)
    return result,summary,delays


def assess(pages,channels,target,minutes,cut=None):
    ids,onset = label_pages(pages,channels)
    end = boundary(ids,target)
    chosen = pages[:end]
    measures,rows,delays = account(chosen,ids[:end],onset,channels,minutes)
    result = dict(reachable=end is not None,matched=measures,
                  cutoff=float(chosen[-1,0]) if len(chosen) else None)
    if len(chosen):
        result['ties'] = int(np.sum(pages[:,0]==chosen[-1,0]))
    if cut is not None:
        n = int(np.sum(pages[:,0]>=cut))
        result['transferred'] = account(pages[:n],ids[:n],onset,channels,minutes)[0]
    alt,_ = label_pages(chosen,channels,True)
    result['backdated'] = account(chosen,alt,onset,channels,minutes,True)[0]
    crossing = np.flatnonzero((alt>=0)&(ids[:end]<0))
    result['late_pages'] = len(crossing)
    if len(crossing):
        i = int(crossing[0])
        _,index,t,send = chosen[i]
        name,_,events = channels[int(index)]
        event = next((a,b) for a,b in events if a<=t<=b)
        result['counterexample'] = dict(channel=name,event=event,peak=int(t),decision=int(send))
    return result,rows,delays
