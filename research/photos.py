"""Download API photo URLs and preserve their observation provenance locally.

Run after ``research.snapshots collect``. A snapshot is today's observation of
the URLs, not evidence that the photos were present at intake. No API key is
sent to image hosts. This command never schedules future downloads.
"""

import argparse
import datetime
import hashlib
import json
import os
import re
import tempfile
import time
from collections import Counter
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

PHOTO_FIELDS = tuple(f'popfile{i}' for i in range(1, 9))
MAX_BYTES = 10 * 1024 * 1024


class PhotoError(ValueError):
    """A stable error code safe to place in a download manifest."""


def checked_url(url, allowed_hosts=()):
    """Only public provider image URLs, or explicitly allowed hosts, are used."""
    try:
        parts = urlsplit(url)
        host = (parts.hostname or '').lower()
        port = parts.port
    except ValueError:
        raise PhotoError('invalid_url') from None
    if (parts.scheme not in {'http', 'https'} or not host or
            parts.username is not None or parts.password is not None or
            port not in {None, 80, 443} or any(c.isspace() for c in url)):
        raise PhotoError('invalid_url')
    if not (host == 'animal.go.kr' or host.endswith('.animal.go.kr') or
            host in allowed_hosts):
        raise PhotoError('unapproved_host')
    return url


class CheckedRedirect(HTTPRedirectHandler):
    def __init__(self, allowed_hosts=()):
        super().__init__()
        self.allowed_hosts = allowed_hosts

    def redirect_request(self, request, fp, code, message, headers, newurl):
        checked_url(newurl, self.allowed_hosts)
        return super().redirect_request(request, fp, code, message, headers, newurl)


def photo_sources(row):
    """Prefer all current original photos, then legacy original, then thumbnail."""
    fields = PHOTO_FIELDS
    if not any(str(row.get(field) or '').strip() for field in fields):
        fields = ('popfile',) if str(row.get('popfile') or '').strip() else ('filename',)
    seen = set()
    for field in fields:
        url = str(row.get(field) or '').strip()
        if url and url not in seen:
            seen.add(url)
            yield field, url


def image_extension(data, content_type):
    mime = content_type.split(';', 1)[0].strip().lower()
    if data.startswith(b'\xff\xd8\xff') and mime in {'image/jpeg', 'image/jpg'}:
        return 'jpg'
    if data.startswith(b'\x89PNG\r\n\x1a\n') and mime == 'image/png':
        return 'png'
    if data[:6] in {b'GIF87a', b'GIF89a'} and mime == 'image/gif':
        return 'gif'
    if data[:4] == b'RIFF' and data[8:12] == b'WEBP' and mime == 'image/webp':
        return 'webp'
    raise PhotoError('invalid_image')


def fetch_photo(url, opener, allowed_hosts=(), max_bytes=MAX_BYTES):
    checked_url(url, allowed_hosts)
    request = Request(url, headers={'User-Agent': 'GyeotResearchPhotoCollector/1.0'})
    with opener.open(request, timeout=30) as response:
        checked_url(response.geturl(), allowed_hosts)
        if response.status != 200:
            raise PhotoError(f'http_{response.status}')
        length = response.headers.get('Content-Length')
        if length:
            try:
                declared_size = int(length)
            except ValueError:
                raise PhotoError('invalid_content_length') from None
            if declared_size < 0:
                raise PhotoError('invalid_content_length')
            if declared_size > max_bytes:
                raise PhotoError('too_large')
        data = response.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise PhotoError('too_large')
        if length and len(data) != int(length):
            raise PhotoError('incomplete_image')
        extension = image_extension(data, response.headers.get('Content-Type', ''))
        return data, extension, response.geturl()


def _key(entry):
    return tuple(entry.get(field) for field in
                 ('snapshot_sha256', 'animal_id', 'source_field', 'source_url'))


def _valid_existing(entry, output):
    try:
        path = (output / entry['path']).resolve()
        path.relative_to(output.resolve())
        return (path.is_file() and path.stat().st_size == entry['bytes'] and
                hashlib.sha256(path.read_bytes()).hexdigest() == entry['sha256'])
    except (KeyError, OSError, ValueError):
        return False


def _store_photo(path, output, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.parent.resolve().relative_to(output.resolve())
    except ValueError:
        raise PhotoError('unsafe_output_path') from None
    # Atomic replacement avoids leaving a partially written successful image.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            file.write(data)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _read_manifest(path):
    """Recover only an unfinished final JSONL write; reject other corruption."""
    previous = {}
    if not path.exists():
        return previous, 0
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    offset = 0
    discarded = 0
    for index, line in enumerate(lines):
        try:
            entry = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            if index != len(lines) - 1 or line.endswith(b'\n'):
                raise ValueError('Corrupt completed manifest line; restore the manifest backup') from None
            # A crash may interrupt the last append before its final newline.
            discarded = len(line)
            break
        if not isinstance(entry, dict) or entry.get('status') not in {'downloaded', 'failed', 'missing'}:
            raise ValueError('Invalid completed manifest record; restore the manifest backup')
        previous[_key(entry)] = entry
        offset += len(line)
    if discarded:
        with path.open('r+b') as stream:
            stream.truncate(offset)
    elif raw and not raw.endswith(b'\n'):
        # The JSON itself survived, but its terminating newline did not.
        with path.open('ab') as stream:
            stream.write(b'\n')
    return previous, discarded


def download(snapshot_path, output_dir, *, limit=None, delay=0.2,
             retry_failed=False, allowed_hosts=(), opener=None, max_bytes=MAX_BYTES):
    """Append one manifest record per attempted photo or animal without photos.

    ``limit`` bounds attempted photo URLs (missing-photo records do not count).
    Successful files are checked by size and SHA-256 before being skipped.
    Failed downloads are retried only with ``retry_failed=True``; damaged or
    missing previously successful files are repaired automatically.
    """
    if limit is not None and limit < 0:
        raise ValueError('limit must be non-negative')
    if delay < 0 or max_bytes <= 0:
        raise ValueError('delay must be non-negative and max_bytes positive')
    raw = Path(snapshot_path).read_bytes()
    snapshot = json.loads(raw)
    if snapshot.get('metadata', {}).get('complete') is not True:
        raise ValueError('A complete snapshot is required')
    rows = snapshot['records']
    expected = snapshot['metadata'].get('total')
    if not isinstance(expected, int) or isinstance(expected, bool) or expected != len(rows):
        raise ValueError('Snapshot total does not match its records')
    ids = [str(row.get('desertionNo') or '').strip() for row in rows]
    if not all(ids) or len(set(ids)) != len(ids):
        raise ValueError('Snapshot has missing or duplicate episode IDs')
    snapshot_hash = hashlib.sha256(raw).hexdigest()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / 'manifest.jsonl'
    previous, discarded = _read_manifest(manifest)
    allowed_hosts = tuple(host.lower() for host in allowed_hosts)
    if any(not re.fullmatch(r'[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?', host)
           for host in allowed_hosts):
        raise ValueError('allow-host must be a bare hostname')
    opener = opener or build_opener(CheckedRedirect(allowed_hosts))
    counts = Counter()
    if discarded:
        counts['recovered_manifest_tail_bytes'] = discarded
    attempts = 0
    with manifest.open('a', encoding='utf-8') as stream:
        for row, ident in zip(rows, ids):
            if row.get('upKindNm') not in {'개', '고양이'}:
                continue
            sources = list(photo_sources(row)) or [('', '')]
            for field, url in sources:
                entry = dict(snapshot_sha256=snapshot_hash, animal_id=ident,
                             source_field=field, source_url=url,
                             snapshot_observed_start=snapshot['metadata'].get('observed_start'),
                             snapshot_observed_end=snapshot['metadata'].get('observed_end'))
                old = previous.get(_key(entry))
                if old and ((old.get('status') == 'downloaded' and _valid_existing(old, output)) or
                            old.get('status') == 'missing' or
                            (old.get('status') == 'failed' and not retry_failed)):
                    counts['skipped'] += 1
                    continue
                if url and limit is not None and attempts >= limit:
                    counts['limit_reached'] = 1
                    return dict(counts)
                entry['download_started_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                if not url:
                    entry.update(status='missing', error='no_photo_url')
                else:
                    if attempts:
                        time.sleep(delay)
                    attempts += 1
                    try:
                        data, extension, final_url = fetch_photo(url, opener, allowed_hosts, max_bytes)
                        digest = hashlib.sha256(data).hexdigest()
                        safe_id = ident if re.fullmatch(r'[A-Za-z0-9_-]{1,80}', ident) else 'id-' + hashlib.sha256(ident.encode()).hexdigest()[:20]
                        relative = f'images/{safe_id}_{field}_{digest}.{extension}'
                        path = output / relative
                        # Content-addressed names keep earlier photo versions available.
                        _store_photo(path, output, data)
                        entry.update(status='downloaded', path=relative, bytes=len(data),
                                     sha256=digest, final_url=final_url,
                                     thumbnail_only=field == 'filename')
                    except (PhotoError, HTTPError, URLError, OSError, HTTPException) as exc:
                        if isinstance(exc, PhotoError):
                            code = str(exc)
                        elif isinstance(exc, HTTPError):
                            code = f'http_{exc.code}'
                        else:
                            code = 'network_or_io_error'
                        entry.update(status='failed', error=code)
                entry['download_finished_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                stream.write(json.dumps(entry, ensure_ascii=False) + '\n')
                stream.flush()
                previous[_key(entry)] = entry
                counts[entry['status']] += 1
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--limit', type=int, help='Maximum photo URLs attempted this run')
    parser.add_argument('--delay', type=float, default=0.2)
    parser.add_argument('--retry-failed', action='store_true')
    parser.add_argument('--allow-host', action='append', default=[],
                        help='Additional verified image hostname, repeatable')
    args = parser.parse_args()
    try:
        counts = download(args.snapshot, args.output_dir, limit=args.limit, delay=args.delay,
                          retry_failed=args.retry_failed, allowed_hosts=args.allow_host)
    except (ValueError, KeyError, OSError):
        parser.exit(1, 'Invalid snapshot, manifest, options, or local output path. No credential-bearing URLs are logged.\n')
    print(json.dumps(counts, ensure_ascii=False, sort_keys=True))


if __name__ == '__main__':
    main()
