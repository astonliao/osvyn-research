"""Rank six-character feature vectors using historical revision outcomes."""
from collections import Counter
import math

BASE = ['weak','prior','long_weak']
MODELS = ['bayes','rates','impact']


def train(records):
    y = Counter()
    columns = Counter()
    freq = Counter()
    changed = Counter()
    for record in records:
        x = record[:6]
        if len(record)!=7 or record[-1] not in '01?' or x[0] not in '01' or not set(x[1:])<=set('0123456'):
            raise ValueError('invalid profile')
        label = int(record[-1]=='1')
        y[label] += 1
        for j,v in enumerate(x):
            columns[label,j,v] += 1
        for key in [x[:1], x[:3], x[:3]+x[-1]]:
            freq[key] += 1
            changed[key] += label
    if not y[1] or not y[0]:
        raise ValueError('both classes required')
    prior = y[1]/sum(y.values())

    def rate(key):
        return (changed[key]+10*prior)/(freq[key]+10)

    def bayes(x):
        def logprob(c):
            return math.log(y[c])+sum(math.log((1+columns[c,j,v])/(y[c]+(7 if j else 2)))
                                      for j,v in enumerate(x))
        return logprob(1)-logprob(0)

    def weak(x):
        return -int(x[1])

    def long_weak(x):
        return (int(x[2]) in (4,5),weak(x))

    return dict(weak=weak,prior=lambda x: rate(x[:1]),long_weak=long_weak,
                bayes=bayes,rates=lambda x:rate(x[:3]),impact=lambda x:rate(x[:3]+x[-1]))


def rank(rows, predict):
    return sorted(range(len(rows)),key=lambda i:predict(rows[i][:6]),reverse=True)


def report(rows,predict):
    selected = rank(rows,predict)[:len(rows)//10]
    chosen = [rows[i] for i in selected]
    return dict(reviewed=len(chosen),caught=sum(s[-1]=='1' for s in chosen),
                unknown_reviewed=sum(s[-1]=='?' for s in chosen),
                from_candidate=sum(s[0]=='1' and s[-1]=='1' for s in chosen))
