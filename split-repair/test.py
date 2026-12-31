import sys,pathlib;sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
import unittest,itertools,random,io
from repair import repair,read
class Tests(unittest.TestCase):
 def test_oracle(self):
  rng=random.Random(95)
  for i in range(420):
   n=rng.randint(1,9)
   groups=[(rng.randint(1,5),0) for _ in range(n)]
   groups=[(m,rng.randint(0,m)) for m,_ in groups]
   rows=[(str(k),j<int(t)) for k,(m,t) in enumerate(groups) for j in range(m)]
   target=sum(t for m,t in groups)
   costs=[sum((m-t if b else t) for (m,t),b in zip(groups,bits))
          for bits in itertools.product([0,1],repeat=n)
          if sum(m*b for (m,t),b in zip(groups,bits))==target]
   if not costs:
    with self.assertRaises(ValueError):repair(rows)
   else:
    x=repair(rows)
    self.assertEqual(sum(x),target)
    self.assertEqual(sum(v!=w for (_,v),w in zip(rows,x)),min(costs))
    self.assertTrue(all(len({w for (k,v),w in zip(rows,x) if k==str(j)})==1 for j in range(n)))
 def test_bad(self):
  for s in ['','id,source,split\na,,test','id,source,split\na,b,train\na,c,test','id,source,split\na,b,dev','id,source,split\n a,b,train','id,source,split\na,b,train,x']:
   with self.assertRaises(ValueError):read(io.StringIO(s))
  with self.assertRaises(ValueError):repair([('a',True),('a',False)])
  with self.assertRaises(ValueError):repair([('a',False),('a',True),('b',True)],limit=1)
 def test_clean(self):
  self.assertEqual(repair([('x',True),('x',True),('y',False)]),[True,True,False])
if __name__=='__main__':unittest.main()
