"""Supplementary cases outside the original evaluation, including omissions and post-commit drift."""
from pathlib import Path
import tempfile
import unittest
import ledger
import handoff
import oversight

BASE = [('East','raw','example','raw','test'),('West','other','outside','other','train')]
MIXED = BASE+[('East','new-source','sibling','raw','train')]
PERMIT = ['raw','other']


class Interventions(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.db = Path(work.name)/'reviews.sqlite'
        ledger.refresh(self.db,BASE,PERMIT,0)
        ledger.plan(self.db,'r',['example'])

    def test_counterexample_incomplete_view(self):
        # A complete replacement is authoritative. A mistaken omission can look like a correction.
        ledger.refresh(self.db,MIXED,PERMIT,1)
        ledger.refresh(self.db,BASE,PERMIT,2)
        self.assertEqual(handoff.recover(self.db,'r')['status'],'queued')

    def test_guard_catches_that_same_omission(self):
        oversight.checked_refresh(self.db,MIXED,PERMIT,1)
        with self.assertRaises(ValueError):
            oversight.checked_refresh(self.db,BASE,PERMIT,2)
        self.assertEqual(handoff.recover(self.db,'r')['status'],'blocked')
        self.assertEqual(oversight.inspect(self.db)['intents'][0]['reasons'][0]['witness'],'sibling')
        with self.assertRaises(ValueError):
            oversight.checked_refresh(self.db,BASE,PERMIT,2,['unrelated'])
        self.assertEqual(oversight.checked_refresh(self.db,BASE,PERMIT,2,['sibling']),3)

    def test_new_sibling_under_both_policies(self):
        ledger.plan(self.db,'second',['example'])
        ledger.refresh(self.db,MIXED,PERMIT,1)
        self.assertEqual(handoff.recover(self.db,'second',policy='item')['status'],'queued')
        self.assertEqual(handoff.recover(self.db,'r')['status'],'blocked')

    def test_past_receipt_and_current_withdrawal(self):
        self.assertEqual(handoff.recover(self.db,'r')['status'],'queued')
        ledger.refresh(self.db,BASE,['other'],1)
        self.assertEqual(handoff.recover(self.db,'r')['revision'],1)
        row = oversight.inspect(self.db)['intents'][0]
        self.assertEqual((row['queued'],row['reasons'][0]['reason']),(1,'no_review_grant'))

    def test_no_evidence_of_unseen_omission(self):
        # No local policy can discover a conflicting row that was never in any snapshot.
        self.assertEqual(handoff.recover(self.db,'r')['status'],'queued')
        self.assertFalse(oversight.inspect(self.db)['intents'][0]['follow_up'])

    def test_restored_permission(self):
        ledger.refresh(self.db,BASE,['other'],1)
        self.assertEqual(handoff.recover(self.db,'r')['status'],'blocked')
        ledger.refresh(self.db,BASE,PERMIT,2)
        self.assertEqual(handoff.recover(self.db,'r')['status'],'queued')

    def test_prior_source_no_longer_bound(self):
        ledger.refresh(self.db,[BASE[1]],['other'],1)
        self.assertEqual(handoff.recover(self.db,'r')['status'],'blocked')
        self.assertEqual(oversight.inspect(self.db)['intents'][0]['reasons'][0]['reason'],'missing_example')

    def test_reparent_to_permitted_root_same_partition(self):
        rows = [('East','raw','example','other-root','test'),BASE[1]]
        ledger.refresh(self.db,rows,['other-root','other'],1)
        self.assertEqual(handoff.recover(self.db,'r')['status'],'blocked')
        self.assertEqual(oversight.inspect(self.db)['intents'][0]['reasons'][0]['reason'],
                         'identity_or_split_changed')


if __name__=='__main__':
    unittest.main(verbosity=2)
