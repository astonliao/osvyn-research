import sys,pathlib,tempfile,json,unittest,sqlite3,concurrent.futures
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from executor import setup, perform, audit, execute

class Test(unittest.TestCase):
 def setUp(self):
  td=tempfile.TemporaryDirectory()
  self.addCleanup(td.cleanup)
  self.db=pathlib.Path(td.name)/'tmp.db'
  setup(self.db)
  self.req=json.loads(pathlib.Path(__file__).with_name('example.json').read_text())
 def test_replay(self):
  result=execute(self.db,self.req,'receipt',['after'])
  self.assertEqual(result,(True,2,112))
  self.assertEqual(audit(self.db,self.req),1)
 def test_race(self):
  with concurrent.futures.ThreadPoolExecutor(2) as pool:
   ids=list(pool.map(lambda _:perform(self.db,self.req,'receipt'),range(2)))
  self.assertEqual(ids[0],ids[1])
  self.assertEqual(audit(self.db,self.req),1)
 def test_key_only_hides_conflict(self):
  old=perform(self.db,self.req,'native')
  other=dict(self.req,payload='different')
  self.assertEqual(old,perform(self.db,other,'native'))
  self.assertEqual(0,audit(self.db,other))
 def test_lost_ack_exhaustion(self):
  self.assertEqual(execute(self.db,self.req,'receipt',['after']*3),(False,3,300))
  self.assertEqual(1,audit(self.db,self.req))
 def test_conflict(self):
  perform(self.db,self.req,'receipt')
  with self.assertRaises(ValueError):perform(self.db,dict(self.req,payload='changed'),'receipt')
  self.assertEqual(audit(self.db,self.req),1)
 def test_atomic(self):
  with self.assertRaises(RuntimeError):perform(self.db,self.req,'receipt',rollback=True)
  self.assertEqual(audit(self.db,self.req),0)
  perform(self.db,self.req,'receipt')
  self.assertEqual(audit(self.db,self.req),1)
 def test_malformed(self):
  for bad in [dict(self.req,tool=''),dict(self.req,tenant=None),dict(self.req,extra=2),{}]:
   with self.assertRaises(ValueError):perform(self.db,bad,'receipt')
 def test_distinct(self):
  for req in [self.req,dict(self.req,intent='second'),dict(self.req,tenant='another')]:
   perform(self.db,req,'receipt')
   self.assertEqual(audit(self.db,req),1)
if __name__=='__main__':unittest.main()
