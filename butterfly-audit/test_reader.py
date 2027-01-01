"""The 45.txt catalog regression must not relax the cohort or rights check."""
import json
import unittest
from unittest.mock import patch
import source


class Metadata(unittest.TestCase):
    @staticmethod
    def block(family,extra):
        data = dict(indexedStructured=dict(tax_order=['Lepidoptera'],tax_family=[family]),
                    descriptiveNonRepeating=dict(online_media=dict(media=[dict(type='Images',**extra)])),
                    freetext={})
        return json.dumps(dict(url='edanmdm:nmnheducation_0',content=data)).encode()

    def replay(self,family,extra):
        block = self.block(family,extra)
        with patch.object(source,'read',side_effect=lambda url,n:block if url.endswith('/45.txt') else b''):
            source.confirm()

    def test_unrelated_external(self):
        # Skip the irrelevant row. The deliberately empty remainder must fail catalog verification.
        collect = source.select
        observed = []
        def inspect(items):
            observed.extend(items)
            return collect(observed)
        with patch.object(source,'select',side_effect=inspect) as select:
            with self.assertRaisesRegex(ValueError,'^invalid source$'):
                self.replay('Lymantriidae',dict(idsId='external'))
            select.assert_called_once()
        self.assertEqual(observed,[])

    def test_missing_protected_identifier(self):
        with self.assertRaises(KeyError) as caught:
            self.replay('Nymphalidae',dict(idsId='external'))
        self.assertEqual(caught.exception.args,('id',))

    def test_missing_usage(self):
        with self.assertRaisesRegex(ValueError,'rights changed'):
            self.replay('Nymphalidae',dict(id='numbered_001',idsId='ark'))
