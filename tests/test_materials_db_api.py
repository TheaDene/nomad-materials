import pytest

from nomad_materials.data_processing.materials_db import pipeline
from nomad_materials.data_processing.materials_db.nomad_api import (
    ArchiveQueryDecodeError,
    NomadClient,
    RateLimitAPIError,
)

MAX_BATCH_SIZE = 2


def test_archive_query_decode_error_is_classified():
    client = NomadClient(attempts=1)

    class Response:
        status_code = 500
        reason = 'Internal Server Error'
        text = (
            '{"detail": {"exception_class": "DecodeError", '
            '"exception": "Input data was truncated"}}'
        )

    class Session:
        def post(self, *args, **kwargs):
            return Response()

    client.s = Session()

    with pytest.raises(ArchiveQueryDecodeError, match='DecodeError'):
        client._post('entries/archive/query', {})
    with pytest.raises(RuntimeError, match='500'):
        client._post('entries/query', {})


def test_rate_limit_retries_same_request_and_honors_retry_after():
    client = NomadClient(attempts=3, backoff_s=1)
    sleeps = []

    class Response:
        def __init__(self, status_code, headers=None):
            self.status_code = status_code
            self.headers = headers or {}
            self.reason = 'Too Many Requests'

        def json(self):
            return {'data': []}

    class Session:
        responses = [
            Response(429, {'Retry-After': '7'}),
            Response(200),
        ]

        def post(self, *args, **kwargs):
            return self.responses.pop(0)

    client.s = Session()
    client._sleep = sleeps.append

    assert client._post('entries/archive/query', {}) == {'data': []}
    assert sleeps == [7.0]


def test_persistent_rate_limit_is_not_a_batch_size_error(tmp_path):
    calls = []

    def fetch(ids):
        calls.append(ids)
        raise RateLimitAPIError('rate limited')

    with pytest.raises(RateLimitAPIError, match='rate limited'):
        pipeline.fetch_entries(
            fetch, ['a', 'b'], tmp_path / 'cache.jsonl', batch=2,
            log=lambda _msg: None)

    assert calls == [['a', 'b']]


def test_fetch_entries_splits_decode_failures_to_smaller_batches(tmp_path, monkeypatch):
    calls = []

    def fetch(ids):
        calls.append(ids)
        if len(ids) > MAX_BATCH_SIZE:
            raise ArchiveQueryDecodeError('truncated archive query')
        return [{'entry_id': eid} for eid in ids]

    monkeypatch.setattr(pipeline, 'parse_hit', lambda hit: hit)

    records, missing = pipeline.fetch_entries(
        fetch, ['a', 'b', 'c', 'd'], tmp_path / 'cache.jsonl', batch=4,
        log=lambda _msg: None)

    assert calls == [['a', 'b', 'c', 'd'], ['a', 'b'], ['c', 'd']]
    assert set(records) == {'a', 'b', 'c', 'd'}
    assert missing == {}


def test_fetch_entries_skips_single_entry_decode_failure(tmp_path, monkeypatch):
    calls = []

    def fetch(ids):
        calls.append(ids)
        if 'bad' in ids:
            raise ArchiveQueryDecodeError('truncated archive query')
        return [{'entry_id': eid} for eid in ids]

    monkeypatch.setattr(pipeline, 'parse_hit', lambda hit: hit)

    records, missing = pipeline.fetch_entries(
        fetch, ['good-1', 'bad', 'good-2'], tmp_path / 'cache.jsonl', batch=3,
        log=lambda _msg: None)

    assert calls == [
        ['good-1', 'bad', 'good-2'],
        ['good-1'],
        ['bad'],
        ['good-2'],
    ]
    assert set(records) == {'good-1', 'good-2'}
    assert missing == {'NOMAD archive query DecodeError': 1}

    records, missing = pipeline.fetch_entries(
        fetch, ['good-1', 'bad', 'good-2'], tmp_path / 'cache.jsonl', batch=3,
        log=lambda _msg: None)
    assert set(records) == {'good-1', 'good-2'}
    assert missing == {'NOMAD archive query DecodeError': 1}
    assert calls == [
        ['good-1', 'bad', 'good-2'],
        ['good-1'],
        ['bad'],
        ['good-2'],
    ]
