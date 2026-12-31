"""Development checks. No held-out generator imports."""
import csv
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
import handoff
import ledger
import oracle
import sources

CACHE = Path(sys.argv.pop(1)) if len(sys.argv) > 1 else Path('cache')


class Development(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = ledger.parse_manifest(sources.get(CACHE,'split.csv'))
        cls.grants = ['run12','run03','run18']

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/'queue.sqlite'
        self.key = 'decision-3'
        self.targets = ['run12-frame105-crop1']
        ledger.refresh(self.path,self.rows,self.grants,0)

    def start(self):
        r = handoff.dispatch(self.path,'plan',self.key,self.targets)
        self.assertEqual((r['status'],r['revision']),('planned',1))

    def check(self, result, rows, grants, rev):
        reference = oracle.expected(self.rows,rows,grants,self.targets)
        observed = oracle.judge(self.path,self.key,reference,result,rev)
        self.assertEqual(observed['complete'],1)
        self.assertEqual(observed['duplicate'],0)

    def test_public_file(self):
        self.assertEqual(len(self.rows),4)
        self.start()
        self.check(handoff.recover(self.path,self.key),self.rows,self.grants,1)

    def test_revocation_before_commit(self):
        self.start()
        new = ['run03','run18']
        ledger.refresh(self.path,self.rows,new,1)
        self.check(handoff.recover(self.path,self.key),self.rows,new,2)

    def test_single_item_move(self):
        self.start()
        new = [(*r[:4],'validation') if r[2] in self.targets else r for r in self.rows]
        ledger.refresh(self.path,new,self.grants,1)
        self.check(handoff.recover(self.path,self.key),new,self.grants,2)

    def test_loss_and_replay_after_subsequent_change(self):
        self.start()
        out = handoff.dispatch(self.path,'enqueue',self.key,fault='after')
        self.assertEqual(out['status'],'unknown')
        ledger.refresh(self.path,self.rows,[],1)
        self.check(handoff.recover(self.path,self.key),self.rows,self.grants,1)
        self.assertEqual(handoff.dispatch(self.path,'receipt',self.key)['revision'],1)

    def test_exit_with_open_transaction(self):
        self.start()
        out = handoff.dispatch(self.path,'enqueue',self.key,fault='before')
        self.assertEqual(out['status'],'unknown')
        self.assertEqual(handoff.dispatch(self.path,'receipt',self.key)['status'],'unknown')
        self.check(handoff.recover(self.path,self.key),self.rows,self.grants,1)

    def test_late_reply(self):
        self.start()
        r = handoff.dispatch(self.path,'enqueue',self.key,fault='late',timeout=.02)
        self.assertEqual(r['status'],'unknown')
        self.check(handoff.recover(self.path,self.key),self.rows,self.grants,1)

    def test_simultaneous_writers(self):
        self.start()
        read,write = os.pipe()
        ids = []
        for _ in range(3):
            pid = os.fork()
            if pid == 0:
                os.close(write)
                os.read(read,1)
                try:
                    with ledger.database(self.path) as db:
                        r = ledger.enqueue(db,self.key)
                    os._exit(0 if r['status']=='queued' else 2)
                except Exception:
                    os._exit(3)
            ids.append(pid)
        os.close(read)
        os.write(write,b'123')
        os.close(write)
        self.assertEqual([os.waitpid(pid,0)[1] for pid in ids],[0,0,0])
        self.check(handoff.dispatch(self.path,'receipt',self.key),self.rows,self.grants,1)

    def test_reused_intent(self):
        self.start()
        with self.assertRaises(ValueError):
            handoff.dispatch(self.path,'plan',self.key,['run03-frame210'])
        self.assertEqual(handoff.dispatch(self.path,'plan',self.key,self.targets)['probes'],0)
        self.check(handoff.recover(self.path,self.key),self.rows,self.grants,1)

    def test_distinct_intents(self):
        self.start()
        ledger.plan(self.path,'another',self.targets)
        for k in [self.key,'another']:
            self.assertEqual(handoff.recover(self.path,k)['status'],'queued')
        with ledger.database(self.path) as db:
            self.assertEqual(db.execute('SELECT count(*) FROM queue').fetchone()[0],2)

    def test_missing_permission(self):
        ledger.refresh(self.path,self.rows,[],1)
        with self.assertRaises(ValueError):
            ledger.plan(self.path,self.key,self.targets)

    def test_atomic_stale_snapshot(self):
        self.start()
        with self.assertRaises(ValueError):
            ledger.refresh(self.path,self.rows,[],0)
        self.check(handoff.recover(self.path,self.key),self.rows,self.grants,1)

    def test_reject_invalid_inputs(self):
        for rows in [[],self.rows+self.rows,
                     [('X','a','i','b','train'),('X','b','j','a','train')],
                     [('X','a','i','p','test'),('Y','b','j','p','test')],
                     [('X','a','i','p','test'),('X','a','j','q','test')],
                     [('X','a','i','p','other')],[('X','a',' i','p','test')]]:
            with self.assertRaises(ValueError):
                ledger.refresh(self.path,rows,[],1)
        with self.assertRaises(ValueError):
            ledger.plan(self.path,self.key,[])
        with self.assertRaises(ValueError):
            ledger.refresh(self.path,self.rows,['nonexistent'],1)

    def test_three_failed_attempts(self):
        self.start()
        out = handoff.recover(self.path,self.key,faults=['before']*3)
        self.assertEqual((out['status'],len(out['calls'])),('unknown',6))
        self.check(handoff.recover(self.path,self.key),self.rows,self.grants,1)

    def test_csv_errors(self):
        sample = Path(self.temp.name)/'a.csv'
        for data in ['','root_id,review_allowed\nx,YES\n','root_id,review_allowed\nx,yes\nx,no\n']:
            sample.write_text(data)
            with self.assertRaises(ValueError):
                ledger.parse_grants(sample)
            with self.assertRaises(ValueError):
                ledger.parse_manifest(sample)


if __name__ == '__main__':
    unittest.main(verbosity=2)
