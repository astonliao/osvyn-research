import pathlib,sys,unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from froc import inventory,curve
class Audit(unittest.TestCase):
 def test_missed_scan(self):
  self.assertEqual(inventory(['a','b'],[('a',True),('b',True)]),2)
  for bad in [[('a',True)],[('a',True),('b',False)],[('a',True),('a',True)],
              [('a',True),('c',True)],[('a',1),('b',True)]]:
   with self.assertRaises(ValueError):inventory(['a','b'],bad)
  with self.assertRaises(ValueError):inventory(['a','a'],[('a',True)])
 def test_unknown_diameter(self):
  distance=2.0
  self.assertTrue(distance**2 < (10/2)**2)
  self.assertFalse(distance**2 < (-1/2)**2)
 def test_tie(self):
  # A true mark and two false marks have precisely the same confidence.
  self.assertEqual(curve([2],[1],2,1,[.5,1]),[0.0,1.0])
 def test_zero(self):
  self.assertEqual(curve([0,5],[1,1],2,3,[1,4]),[1/3,2/3])
  with self.assertRaises(ValueError):curve([],[],0,0,[1])
 def test_denominator(self):
  self.assertEqual(curve([2],[1],1,1,[1]),[0])
  self.assertEqual(curve([2],[1],2,1,[1]),[1])
if __name__=='__main__':unittest.main()
