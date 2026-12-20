"""Check that the hosted iframe has all required local resources and safe routing."""
import base64
import json
import re
import unittest
from web.streamlit_bundle import build_html


class StreamlitBundleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = build_html('https://homeless.streamlit.app/', '441407202500085')
        match = re.search(r'globalThis\.__GYEOT_EMBED__=(.*?);</script>', cls.html)
        cls.payload = json.loads(match.group(1))

    def test_local_images_and_model_are_embedded(self):
        self.assertEqual(len(self.payload['animals']), 20)
        model = self.payload['model']
        if model.get('kind') == 'piecewise_risk_net_v1':
            self.assertEqual(len(model['causes']), 6)
            self.assertGreaterEqual(len(model['members']), 1)
            self.assertEqual(model['label_source'], 'final_state_update_time_proxy')
        else:
            self.assertEqual(len(model['w']), 62)
        self.assertEqual(len(self.payload['assets']), 6)
        for source in self.payload['assets'].values():
            self.assertTrue(source.startswith('data:image/jpeg;base64,'))
            self.assertGreater(len(base64.b64decode(source.split(',', 1)[1])), 1000)
        self.assertNotIn('src="app.js"', self.html)
        self.assertNotIn('href="styles.css"', self.html)
        self.assertNotIn("from './model.js'", self.html)
        self.assertIn('from \'data:text/javascript;base64,', self.html)

    def test_sample_deep_link_is_preserved(self):
        self.assertEqual(self.payload['initialRoute'], 'animals/441407202500085')

    def test_research_summary_identifies_same_experiment_and_limitations(self):
        summary = self.payload['lifecycleSummary']
        self.assertTrue(self.payload['model']['model_version'].startswith(summary['version']))
        self.assertTrue(summary['research_only'])
        self.assertFalse(summary['external_validation'])
        self.assertGreater(len(summary['metrics']), 0)
        self.assertLessEqual(summary['dataset']['eligible'], summary['dataset']['rows'])
        self.assertGreater(len(summary['limitations']), 0)
        self.assertGreater(len(summary['calibration_bins']), 0)
        self.assertEqual(len(summary['calibration_source_sha256']), 64)

    def test_unrecognized_query_does_not_become_route_or_html(self):
        value = '</script><script>unexpected()</script>'
        html = build_html('https://homeless.streamlit.app/?text=' + value, value)
        self.assertNotIn(value, html)
        match = re.search(r'globalThis\.__GYEOT_EMBED__=(.*?);</script>', html)
        payload = json.loads(match.group(1))
        self.assertEqual(payload['initialRoute'], 'home')
        self.assertTrue(payload['appUrl'].endswith(value))


if __name__ == '__main__':
    unittest.main()
