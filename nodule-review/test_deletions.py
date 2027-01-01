import itertools
import random
import unittest
from deletions import profile
from test_metric import example


def exact(arm,subset):
    people = [arm[i] for i in subset]
    false = [x for p in people for x in p.false]
    return sum(t>-float('inf') and sum(v>=t for v in false)<=len(subset)
               for p in people for t in p.best)


class Stress(unittest.TestCase):
    def test_exhaustive(self):
        rng = random.Random(7721)
        for trial in range(256):
            n = rng.randrange(5,10)
            refs = [1+rng.randrange(3) for _ in range(4)]+[rng.randrange(3) for _ in range(n-4)]
            arms = [[example(str(i),rng.choices([0,1,2,3,4,-float('inf')],k=r),
                             rng.choices(range(5),k=rng.randrange(6))) for i,r in enumerate(refs)]
                    for _ in range(2)]
            for row in profile(*arms,limit=3):
                all_cases = []
                for keep in itertools.combinations(range(n),n-row['removed']):
                    u,v = (int(exact(a,keep)) for a in arms)
                    all_cases.append((u-v,100*(u-v)-3*sum(refs[i] for i in keep)))
                for i,key in enumerate(['lead','target']):
                    self.assertEqual(row[key]['minimum'],min(x[i] for x in all_cases))

    def test_rejects_duplicated_person(self):
        a = [example('x',[1.],[])]*2
        with self.assertRaises(ValueError):
            profile(a,a,0)

    def test_empty(self):
        a = [example(str(i),[1.]*i,[]) for i in range(2)]
        with self.assertRaises(ValueError):
            profile(a,a,1)

