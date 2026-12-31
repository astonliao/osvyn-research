import unittest,sys,pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from contours import mask,dice,gap

class Test(unittest.TestCase):
 def test_empty(self):
  self.assertEqual(dice({},{}),1)
  self.assertEqual(dice({},{0:[(1,2)]}),0)
  with self.assertRaises(ValueError):gap([],[],[],[])
 def test_partial(self):
  a=[(1,1),(3,1),(3,3),(1,3)]
  b=[(2,1),(4,1),(4,3),(2,3)]
  self.assertEqual(dice(mask(a),mask(b)),0.5)
  self.assertEqual(dice(mask(a),mask(a[::-1])),1)
 def test_oracle(self):
  for pts in [[(0,0),(9,1),(3,9)],[(1,1),(9,1),(9,6),(4,3),(1,5)],[(0,3),(5,1),(2,7),(8,8)]]:
   spans=mask(pts)
   for x in range(11):
    for y in range(11):
     u,v=x+.5,y+.5
     right=sum((b>v)!=(d>v) and a+(v-b)*(c-a)/(d-b)>u
               for (a,b),(c,d) in zip(pts,pts[1:]+pts[:1]))
     self.assertEqual(any(i<=x<j for i,j in spans.get(y,[])),bool(right%2))
 def test_known_ratio(self):
  def box(h):return [(0,0),(1,0),(1,h),(0,h)]
  self.assertAlmostEqual(gap(box(1),box(2),box(3),box(4)),0.25)
 def test_review(self):
  from run import measure
  x=[[[.95,.95,.20],[.85,.9,.10]],[[.51,.99,.01],[.98,.92,.02]]]*2
  r=measure(x)
  self.assertEqual(r["budget"],1)
  self.assertEqual(r["captured"],[1,0])
  self.assertEqual(r["flags"],2)
  self.assertIsNone(measure([x[1]]*4))
if __name__=='__main__':unittest.main()
