"""The public model sync must never restore record-derived verification rows."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from web.scripts import sync_lifecycle_model as exporter


class PublicReferenceTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.model={'kind':'piecewise_risk_net_v1','research_only':True,'model_version':'fixture_v1_model'}
        self.path=self.root/'web_model.json'
        self.path.write_text(json.dumps(self.model))
        self.provenance={'fully_synthetic_inputs':True,'source_records_used':0,
                         'model_version':self.model['model_version'],
                         'model_sha256':hashlib.sha256(self.path.read_bytes()).hexdigest()}

    def tearDown(self):
        self.temp.cleanup()

    def test_fully_fictional_reference_for_exact_model_is_accepted(self):
        exporter.validate_public_reference({'provenance':self.provenance},self.path,self.model)

    def test_relabelled_real_records_and_stale_models_are_rejected(self):
        with self.assertRaisesRegex(ValueError,'fully synthetic'):
            exporter.validate_public_reference({'privacy':'Synthetic IDs only'},self.path,self.model)
        bad=dict(self.provenance,source_records_used=20)
        with self.assertRaisesRegex(ValueError,'zero source records'):
            exporter.validate_public_reference({'provenance':bad},self.path,self.model)
        bad=dict(self.provenance,model_sha256='0'*64)
        with self.assertRaisesRegex(ValueError,'exact model'):
            exporter.validate_public_reference({'provenance':bad},self.path,self.model)

    def test_sync_rejects_before_mutating_any_public_file(self):
        (self.root/'summary.json').write_text(json.dumps({'version':'fixture_v1'}))
        reference=self.root/'derived.json';reference.write_text(json.dumps({'privacy':'IDs replaced only'}))
        public=self.root/'public';(public/'data').mkdir(parents=True)
        old=public/'data/model.json';old.write_text('unchanged public model')
        with patch.object(exporter,'WEB',public):
            with self.assertRaisesRegex(ValueError,'fully synthetic'):
                exporter.sync(self.root,reference)
        self.assertEqual(old.read_text(),'unchanged public model')


if __name__=='__main__':
    unittest.main()
