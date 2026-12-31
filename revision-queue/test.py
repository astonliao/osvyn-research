import sys,pathlib,unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from source import features,which
from model import train,rank,report
class Test(unittest.TestCase):
 def test_no_leak(self):
  r=dict(koi_pdisposition='CANDIDATE',koi_model_snr='',koi_period='7',koi_duration='1',koi_depth='2',koi_impact='0')
  self.assertEqual(features(r),features(dict(r,koi_score='1',future='FALSE POSITIVE',kepoi_name='x')))
  with self.assertRaises(ValueError):features(dict(r,koi_period='nan'))
 def test_split(self):
  self.assertEqual([which(k) for k in range(10,15)],['train']*3+['dev','test'])
 def test_empty(self):
  with self.assertRaises(ValueError):train([])
 def test_ties(self):
  x='100000'
  rows=[x+'?' for _ in range(9)]+[x+'1']
  fits=train([x+'1',x+'0'])
  for method in fits:
   self.assertEqual(rank(rows,fits[method]),list(range(10)))
   self.assertEqual(report(rows,fits[method])['unknown_reviewed'],1)
   self.assertEqual(report(rows,fits[method])['caught'],0)
 def test_change(self):
  fit=train(['1000001']*20+['0000000']*20)
  for name in ['bayes','rates','impact','prior']:
   self.assertEqual(rank(['0000001','1000000'],fit[name]),[1,0])
if __name__=='__main__':unittest.main()
