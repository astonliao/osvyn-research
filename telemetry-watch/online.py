"""Scalar streaming implementation, independent of the batch detector and its array library."""
import argparse
from collections import deque
import csv
import math
from pathlib import Path
from statistics import mean, pvariance


def ridge(train):
    # Solve the regularized normal equations by a small independent Cholesky factorization.
    if len(train)<25 or not all(map(math.isfinite,train)):
        raise ValueError('Need 25 or more finite training observations')
    center = mean(train)
    variance = pvariance(train)
    x = [v-center for v in train]
    columns = [x[j:len(x)-12+j] for j in range(13)]
    reg = .001*(len(x)-12)*max(.0001,variance)
    def cross(i,j):
        return math.fsum(a*b for a,b in zip(columns[i],columns[j]))
    L = [[0.]*12 for _ in range(12)]
    for i in range(12):
        for j in range(i+1):
            g = cross(i,j)-sum(L[i][k]*L[j][k] for k in range(j))
            L[i][j] = math.sqrt(g+reg) if i==j else g/L[j][j]
    y,w = [0.]*12,[0.]*12
    for i in range(12):
        y[i] = (cross(i,12)-sum(L[i][j]*y[j] for j in range(i)))/L[i][i]
    for i in reversed(range(12)):
        w[i] = (y[i]-sum(L[j][i]*w[j] for j in range(i+1,12)))/L[i][i]
    scale = max(.01,mean(abs(a-b) for a,b in zip(train,train[1:])))
    return w,center,scale


class Monitor:
    """One instance per channel. A forecast must already exist when its target arrives."""
    def __init__(self,train,span,cut):
        if span<1 or not math.isfinite(cut) or cut<0:
            raise ValueError('Invalid detector settings')
        self.weights,self.center,self.scale = ridge(train)
        self.history = deque(maxlen=12)
        self.window = deque(maxlen=17)
        self.background = [1.,1.,1.]
        self.smooth = [0.,0.,0.]
        self.a = 2/(1+span)
        self.cut = cut
        self.clock = -1
        self.started = False

    def observe(self,value,forecast):
        if not math.isfinite(value) or (forecast is not None and not math.isfinite(forecast)):
            raise ValueError('Nonfinite measurement or forecast')
        if forecast is None:
            if self.started:
                raise ValueError('Missing forecast. Restart after a gap.')
            self.history.append(value)
            self.clock += 1
            return None
        if len(self.history)<12:
            raise ValueError('Need twelve prior measurements')
        self.started = True
        self.clock += 1
        ar = self.center+math.fsum((v-self.center)*w for v,w in zip(self.history,self.weights))
        votes = []
        for i,pred in enumerate((forecast,ar,self.history[-1])):
            err = abs(value-pred)/self.scale
            self.smooth[i] += self.a*(err-self.smooth[i])
            prior = self.background[i]
            votes.append(self.smooth[i]/prior)
            self.background[i] = max(.1,prior+(min(5*prior,err)-prior)*(2/257))
        self.history.append(value)
        self.window.append(sorted(votes)[1])
        if len(self.window)==17:
            mid = self.window[8]
            if mid>=self.cut and self.window.index(max(self.window))==8:
                return (self.clock-8,self.clock,mid)
        return None


def rows(path,fields):
    with path.open(newline='',encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames!=fields:
            raise ValueError('Expected '+','.join(fields))
        for row in reader:
            if None in row or None in row.values():
                raise ValueError('Wrong row width')
            yield row


def execute(training,incoming,output,span,cut):
    train = [float(r['value']) for r in rows(training,['value'])]
    agent = Monitor(train,span,cut)
    with output.open('x',newline='') as f:
        w = csv.writer(f)
        w.writerow(['peak_tick','decision_tick','score'])
        for row in rows(incoming,['value','prediction']):
            page = agent.observe(float(row['value']),None if row['prediction']=='' else float(row['prediction']))
            if page is not None:
                w.writerow(page)
        if len(agent.window)<17:
            raise ValueError('Too few scored samples')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['training','incoming','new_output']:
        parser.add_argument(key,type=Path)
    parser.add_argument('--span',type=int,default=16)
    parser.add_argument('--cut',type=float,required=True)
    a = parser.parse_args()
    execute(a.training,a.incoming,a.new_output,a.span,a.cut)
