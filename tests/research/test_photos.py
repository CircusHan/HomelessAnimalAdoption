import io
import json
import tempfile
import unittest
from http.client import IncompleteRead
from pathlib import Path
from unittest.mock import Mock
from urllib.error import HTTPError

from research.photos import CheckedRedirect, PhotoError, checked_url, download, fetch_photo, photo_sources

PHOTO = b'\xff\xd8\xff' + b'test-photo'
URL = 'https://www.animal.go.kr/files/photo.jpg'


class Response(io.BytesIO):
    status = 200

    def __init__(self, data=PHOTO, content_type='image/jpeg', url=URL, **headers):
        super().__init__(data)
        self.headers = {'Content-Type': content_type, **headers}
        self.url = url

    def geturl(self):
        return self.url


class PhotoTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.snapshot = self.root / 'snapshot.json'
        self.output = self.root / 'photos'

    def write_snapshot(self, rows, complete=True):
        self.snapshot.write_text(json.dumps(dict(metadata=dict(complete=complete, total=len(rows),
            observed_start='2026-12-20T00:00:00+00:00', observed_end='2026-12-20T00:01:00+00:00'),
            records=rows)), encoding='utf-8')

    def manifest(self):
        return [json.loads(line) for line in (self.output / 'manifest.jsonl').read_text().splitlines()]

    def test_current_originals_and_legacy_fallback(self):
        row = dict(popfile1=URL, popfile2=URL, popfile3=URL + '2', popfile='old', filename='thumb')
        self.assertEqual(list(photo_sources(row)), [('popfile1', URL), ('popfile3', URL + '2')])
        self.assertEqual(list(photo_sources(dict(popfile='old', filename='thumb'))), [('popfile', 'old')])
        self.assertEqual(list(photo_sources(dict(filename='thumb'))), [('filename', 'thumb')])

    def test_success_resume_and_corrupt_file_repair(self):
        self.write_snapshot([dict(desertionNo='123', upKindNm='개', popfile1=URL)])
        opener = Mock()
        opener.open.side_effect = lambda *a, **k: Response()
        self.assertEqual(download(self.snapshot, self.output, opener=opener, delay=0), {'downloaded': 1})
        entry = self.manifest()[0]
        self.assertEqual(entry['source_url'], URL)
        self.assertEqual(entry['animal_id'], '123')
        self.assertEqual(len(entry['snapshot_sha256']), 64)
        self.assertEqual(download(self.snapshot, self.output, opener=opener, delay=0), {'skipped': 1})
        self.assertEqual(opener.open.call_count, 1)
        (self.output / entry['path']).write_bytes(b'corrupt')
        self.assertEqual(download(self.snapshot, self.output, opener=opener, delay=0), {'downloaded': 1})
        self.assertEqual((self.output / entry['path']).read_bytes(), PHOTO)
        self.assertEqual(len(self.manifest()), 2)

    def test_failed_and_missing_continue_and_retry(self):
        self.write_snapshot([
            dict(desertionNo='one', upKindNm='개', popfile1=URL),
            dict(desertionNo='two', upKindNm='고양이'),
            dict(desertionNo='three', upKindNm='개', popfile1=URL + '3'),
            dict(desertionNo='other', upKindNm='기타', popfile1=URL),
        ])
        opener = Mock()
        opener.open.side_effect = [HTTPError(URL, 404, 'secret-url', None, None), Response(url=URL + '3')]
        counts = download(self.snapshot, self.output, opener=opener, delay=0)
        self.assertEqual(counts, {'failed': 1, 'missing': 1, 'downloaded': 1})
        self.assertEqual(self.manifest()[0]['error'], 'http_404')
        self.assertEqual(download(self.snapshot, self.output, opener=opener, delay=0), {'skipped': 3})
        opener.open.side_effect = lambda *a, **k: Response()
        self.assertEqual(download(self.snapshot, self.output, opener=opener, delay=0, retry_failed=True),
                         {'downloaded': 1, 'skipped': 2})

    def test_malformed_image_content_and_size(self):
        for response, code in [
            (Response(b'<html>error</html>', 'image/jpeg'), 'invalid_image'),
            (Response(PHOTO, 'text/html'), 'invalid_image'),
            (Response(PHOTO, **{'Content-Length': '50'}), 'too_large'),
            (Response(PHOTO * 3), 'too_large'),
            (Response(PHOTO, **{'Content-Length': '15'}), 'incomplete_image'),
        ]:
            opener = Mock()
            opener.open.return_value = response
            with self.subTest(code=code), self.assertRaisesRegex(PhotoError, code):
                fetch_photo(URL, opener, max_bytes=20)

    def test_host_auth_and_redirect_validation(self):
        for url in ['file:///tmp/a.jpg', 'http://localhost/a', 'http://animal.go.kr.evil.test/a',
                    'https://user:pass@www.animal.go.kr/a', 'https://www.animal.go.kr:123/a']:
            with self.subTest(url=url), self.assertRaises(PhotoError):
                checked_url(url)
        self.assertEqual(checked_url('https://cdn.example.test/a', ('cdn.example.test',)), 'https://cdn.example.test/a')
        with self.assertRaises(PhotoError):
            CheckedRedirect().redirect_request(None, None, 302, '', {}, 'http://localhost/a')
        opener = Mock()
        opener.open.return_value = Response(url='https://unapproved.test/a')
        with self.assertRaises(PhotoError):
            fetch_photo(URL, opener)

    def test_path_safe_ids_and_limit(self):
        self.write_snapshot([dict(desertionNo='../escape', upKindNm='개', popfile1=URL,
                                  popfile2=URL + '2')])
        opener = Mock()
        opener.open.side_effect = lambda *a, **k: Response()
        self.assertEqual(download(self.snapshot, self.output, opener=opener, delay=0, limit=1),
                         {'downloaded': 1, 'limit_reached': 1})
        entry = self.manifest()[0]
        self.assertEqual(entry['animal_id'], '../escape')
        self.assertNotIn('..', entry['path'])
        self.assertTrue((self.output / entry['path']).is_file())

    def test_incomplete_snapshot_and_duplicate_ids_rejected(self):
        self.write_snapshot([], complete=False)
        with self.assertRaisesRegex(ValueError, 'complete snapshot'):
            download(self.snapshot, self.output)
        self.write_snapshot([dict(desertionNo='a'), dict(desertionNo='a')])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            download(self.snapshot, self.output)

    def test_interrupted_response_is_recorded_without_aborting_later_photos(self):
        self.write_snapshot([dict(desertionNo='123', upKindNm='개', popfile1=URL, popfile2=URL + '2')])
        opener = Mock()
        opener.open.side_effect = [IncompleteRead(b'partial'), Response(url=URL + '2')]
        self.assertEqual(download(self.snapshot, self.output, opener=opener, delay=0),
                         {'failed': 1, 'downloaded': 1})
        self.assertEqual(self.manifest()[0]['error'], 'network_or_io_error')

    def test_incorrect_snapshot_total_is_rejected(self):
        self.write_snapshot([dict(desertionNo='a')])
        snapshot = json.loads(self.snapshot.read_text())
        snapshot['metadata']['total'] = 2
        self.snapshot.write_text(json.dumps(snapshot))
        with self.assertRaisesRegex(ValueError, 'total does not match'):
            download(self.snapshot, self.output)

    def test_interrupted_manifest_tail_is_recovered(self):
        self.write_snapshot([dict(desertionNo='123', upKindNm='개', popfile1=URL, popfile2=URL + '2')])
        opener = Mock()
        opener.open.side_effect = lambda *a, **k: Response()
        download(self.snapshot, self.output, opener=opener, delay=0, limit=1)
        manifest = self.output / 'manifest.jsonl'
        partial = b'{"snapshot_sha256":"cut-off'
        with manifest.open('ab') as stream:
            stream.write(partial)
        self.assertEqual(download(self.snapshot, self.output, opener=opener, delay=0),
                         {'recovered_manifest_tail_bytes': len(partial), 'skipped': 1, 'downloaded': 1})
        self.assertEqual(len(self.manifest()), 2)
        self.assertEqual(opener.open.call_count, 2)

    def test_completed_corrupt_manifest_line_is_not_silently_discarded(self):
        self.write_snapshot([])
        self.output.mkdir()
        manifest = self.output / 'manifest.jsonl'
        corrupted = b'{"truncated":\n'
        manifest.write_bytes(corrupted)
        with self.assertRaisesRegex(ValueError, 'Corrupt completed manifest'):
            download(self.snapshot, self.output)
        self.assertEqual(manifest.read_bytes(), corrupted)


if __name__ == '__main__':
    unittest.main()
