"""Check that the hosted iframe has all required local resources and safe routing."""
import base64
import json
import re
import unittest
from web.streamlit_bundle import build_html


class StreamlitBundleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = build_html('https://gyeot.example/', '441407202500085')
        match = re.search(r'globalThis\.__GYEOT_EMBED__=(.*?);</script>', cls.html)
        cls.payload = json.loads(match.group(1))

    def test_local_images_and_model_are_embedded(self):
        self.assertEqual(len(self.payload['animals']), 20)
        self.assertEqual(len(self.payload['model']['w']), 62)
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

    def test_unrecognized_query_does_not_become_route_or_html(self):
        value = '</script><script>unexpected()</script>'
        html = build_html('https://gyeot.example/?text=' + value, value)
        self.assertNotIn(value, html)
        match = re.search(r'globalThis\.__GYEOT_EMBED__=(.*?);</script>', html)
        payload = json.loads(match.group(1))
        self.assertEqual(payload['initialRoute'], 'home')
        self.assertTrue(payload['appUrl'].endswith(value))


if __name__ == '__main__':
    unittest.main()
