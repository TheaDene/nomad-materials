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


class _Response:
    def __init__(self, status_code, headers=None, payload=None):
        self.status_code = status_code
        self.headers = headers or {}
        self.reason = 'Too Many Requests' if status_code == 429 else 'OK'
        self.text = ''
        self.content = b'{}'
        self._payload = payload or {'data': []}

    def json(self):
        return self._payload


def _client(responses, **kw):
    client = NomadClient(**kw)
    sleeps, waits = [], []

    class Session:
        def post(self, *args, **kwargs):
            return responses.pop(0)

    client.s = Session()
    client._sleep = sleeps.append
    client.on_wait = waits.append
    return client, sleeps, waits


def test_rate_limit_waits_do_not_use_up_the_attempts():
    """As dev_phd/extend_dataset: exponential waits (5, 10, 20 s ...) up to
    120 s, the same request again, attempts untouched; on_wait before each
    wait (heartbeats in an activity)."""
    responses = [_Response(429)] * 3 + [_Response(200)]
    client, sleeps, waits = _client(list(responses), attempts=1)
    assert client._post('entries/archive/query', {}) == {'data': []}
    assert sleeps == waits == [5.0, 10.0, 20.0]
    assert client.rate_limit_waited_s == 35.0


def test_rate_limit_wait_is_capped_and_then_retryable():
    responses = [_Response(429)] * 10
    client, sleeps, _ = _client(responses, rate_limit_max_wait_s=12.0)
    with pytest.raises(RateLimitAPIError, match='waited 5 s of at most 12 s'):
        client._post('entries/archive/query', {})
    assert sleeps == [5.0]                      # 5 + 10 would exceed 12


def test_rate_limit_single_wait_is_at_most_120_s():
    responses = [_Response(429)] * 8 + [_Response(200)]
    client, sleeps, _ = _client(responses, rate_limit_max_wait_s=10_000)
    client._post('entries/query', {})
    assert max(sleeps) == 120.0 and sleeps[:3] == [5.0, 10.0, 20.0]


def test_index_pages_step_down_the_ladder_and_start_again_at_the_top():
    from nomad_materials.data_processing.materials_db.nomad_api import (
        INDEX_PAGE_LADDER,
        TransientAPIError,
    )

    assert INDEX_PAGE_LADDER == (5000, 1000, 200)
    client = NomadClient()
    sizes = []
    pages = iter([
        {'data': [{'entry_id': 'e1', 'results': {'material': {'material_id': 'm'}}}],
         'pagination': {'next_page_after_value': 'e1'}},
        {'data': [{'entry_id': 'e2', 'results': {'material': {'material_id': 'm'}}}],
         'pagination': {}},
    ])
    fail = {5000: 1, 1000: 1}           # first page: 5000 and 1000 fail once

    def post(path, body, timeout=300):
        size = body['pagination']['page_size']
        sizes.append(size)
        if fail.get(size):
            fail[size] -= 1
            raise TransientAPIError('504')
        return next(pages)

    client._post = post
    assert list(client.iter_index({})) == [('e1', 'm'), ('e2', 'm')]
    assert sizes == [5000, 1000, 200, 5000]


def test_index_paging_gives_up_below_the_smallest_page():
    from nomad_materials.data_processing.materials_db.nomad_api import TransientAPIError

    client = NomadClient()

    def post(path, body, timeout=300):
        raise TransientAPIError('504')

    client._post = post
    with pytest.raises(TransientAPIError):
        list(client.iter_index({}))
