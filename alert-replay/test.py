import sys,pathlib,unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from score import evaluate, group

class Audit(unittest.TestCase):
 def test_gap(self):
  self.assertEqual(group([0,2],{1},'missing'),[[0,2]])
  self.assertEqual(group([0,2],set(),'missing'),[[0],[2]])
  self.assertEqual(group([0,3],{1,2},'missing'),[[0],[3]])
 def test_no_phantom(self):
  self.assertEqual(evaluate([[1,1]],[[0,2]])['detected'],{})
 def test_two_incidents(self):
  truth=[[0,0],[2,2]]
  self.assertEqual(evaluate(truth,group([0,2],set(),'missing'))['detected'],{0:0,1:0})
  self.assertEqual(len(evaluate(truth,group([0,2],{1},'missing'))['detected']),1)
 def test_early(self):
  self.assertEqual(evaluate([[2,8]],[[0,3],[5],[10]]),dict(detected={0:1},repeat=1,false=1))
 def test_invalid(self):
  for p,m in [([2,1],set()),([1,1],set()),([3],{3})]:
   with self.assertRaises(ValueError):group(p,m,'missing')
  with self.assertRaises(ValueError):evaluate([[3,2]],[])
if __name__=='__main__':unittest.main()
