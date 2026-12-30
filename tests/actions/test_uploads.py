"""uploads.NomadUploads: the checks of a personal access token (NOMAD's PAT
service on a fake repository record) and the calls to NOMAD's HTTP API (a
small local HTTP server that answers like NOMAD)."""

import io
import json
import threading
import zipfile
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

pytest.importorskip('temporalio')
pytest.importorskip('nomad')
from nomad_fakes import PAT  # noqa: E402
from pydantic import SecretStr  # noqa: E402

from nomad_materials.actions.materials.run_state import (  # noqa: E402
    RunConfigError,
)
from nomad_materials.actions.materials.uploads import (  # noqa: E402
    NomadUploads,
    UploadAPIError,
)

TOKEN = SecretStr(PAT)
NAME = 'Materials run r1'


# --------------------------------------------------------------------------- #
# the token
# --------------------------------------------------------------------------- #
@pytest.fixture
def pats(monkeypatch):
    """The PATs NOMAD knows: raw token -> record (as authenticate returns)."""
    from nomad.auth.pat import pat_service

    known = {}
    monkeypatch.setattr(pat_service, 'authenticate', known.get)
    return known


def record(hours=100, scopes=('uploads:read', 'uploads:write'), aware=False):
    until = datetime.now(timezone.utc) + timedelta(hours=hours) if hours else None
    if until and not aware:
        until = until.replace(tzinfo=None)               # as MongoDB returns it
    return SimpleNamespace(user_id='svc', scopes=tuple(scopes), expired_at=until)


@pytest.mark.parametrize('kw', [
    {}, {'aware': True}, {'hours': None},
    {'scopes': ('uploads:read', 'uploads:write', 'entries:read')}])
def test_the_account_of_a_good_pat(pats, kw):
    pats[PAT] = record(**kw)
    assert NomadUploads('http://x').account(TOKEN, 24) == 'svc'


@pytest.mark.parametrize('scopes', [
    ('projects:read', 'projects:write'),
    ('uploads:read', 'uploads:write'),
    ('uploads:read', 'projects:write'),
])
def test_old_and_new_scope_names_are_accepted(pats, scopes):
    pats[PAT] = record(scopes=scopes)
    assert NomadUploads('http://x').account(TOKEN, 24) == 'svc'


@pytest.mark.parametrize('scopes, missing', [
    (['projects:read'], 'projects:write'),
    (['entries:read'], 'projects:read, projects:write'),
])
def test_only_the_missing_scopes_are_named(pats, scopes, missing):
    pats[PAT] = record(scopes=scopes)
    with pytest.raises(RunConfigError) as error:
        NomadUploads('http://x').account(TOKEN, 24)
    assert f'lacks the scope(s) {missing}: ' in str(error.value)


@pytest.mark.parametrize('rec, message', [
    (None, 'not valid'),
    (record(hours=23), 'less than 24 hours'),
    (record(hours=23, aware=True), 'less than 24 hours'),
])
def test_a_pat_that_cannot_do_the_work_is_refused(pats, rec, message):
    if rec is not None:
        pats[PAT] = rec
    with pytest.raises(RunConfigError, match=message) as e:
        NomadUploads('http://x').account(TOKEN, 24)
    assert PAT not in str(e.value)


# --------------------------------------------------------------------------- #
# the API
# --------------------------------------------------------------------------- #
@pytest.fixture
def api():
    """NOMAD's API: ``calls`` it got, ``answers`` {(method, path): (status,
    body, headers)} instead of the normal ones, the ``uploads`` it has."""
    state = SimpleNamespace(calls=[], answers={}, uploads=[])

    class Handler(BaseHTTPRequestHandler):
        def _handle(self):
            url = urlsplit(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            length = int(self.headers.get('Content-Length') or 0)
            body = self.rfile.read(length)
            state.calls.append(SimpleNamespace(
                method=self.command, path=url.path, query=query, body=body,
                token=self.headers.get('Authorization')))
            status, answer, headers = state.answers.get(
                (self.command, url.path)) or (200, self._normal(query), {})
            data = answer if isinstance(answer, bytes) else json.dumps(answer).encode()
            self.send_response(status)
            for k, v in {'Content-Length': str(len(data)), **headers}.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = do_PUT = _handle

        def _normal(self, query):
            if self.command == 'GET':
                return {'data': state.uploads}
            if self.command == 'POST':
                return {'upload_id': 'new', 'data': {'upload_id': 'new'}}
            return {'upload_id': 'new'}

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state.url = f'http://127.0.0.1:{server.server_port}/api/v1'
    state.client = NomadUploads(state.url + '/')
    yield state
    server.shutdown()
    server.server_close()


def test_the_upload_is_created_by_name(api):
    assert api.client.create(TOKEN, 'svc', NAME) == 'new'
    assert [(c.method, c.path, c.query) for c in api.calls] == [
        ('GET', '/api/v1/uploads', {'upload_name': NAME}),
        ('POST', '/api/v1/uploads', {'upload_name': NAME})]
    assert {c.token for c in api.calls} == {f'Bearer {PAT}'}
    assert api.calls[1].body == b''                      # an empty upload


def test_an_upload_created_before_a_crash_is_found(api):
    api.uploads += [
        # somebody else shared one of that name with the account
        {'upload_id': 'theirs', 'upload_name': NAME, 'main_author': 'other'},
        {'upload_id': 'similar', 'upload_name': NAME + '0', 'main_author': 'svc'},
        {'upload_id': 'mine', 'upload_name': NAME, 'main_author': 'svc'}]
    assert api.client.create(TOKEN, 'svc', NAME) == 'mine'
    assert [c.method for c in api.calls] == ['GET']


def test_the_entries_are_sent_as_one_zip_file(api, tmp_path):
    path = tmp_path / 'entries.zip'
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('Q/Q.archive.json', '{}')
    api.client.add_and_process(TOKEN, 'up1', path)
    get, put = api.calls
    assert (get.method, get.path) == ('GET', '/api/v1/uploads/up1')
    assert (put.method, put.path) == ('PUT', '/api/v1/uploads/up1/raw/')
    assert put.query == {'file_name': 'entries.zip'} and put.token == f'Bearer {PAT}'
    with zipfile.ZipFile(io.BytesIO(put.body)) as z:
        assert z.namelist() == ['Q/Q.archive.json']


@pytest.mark.parametrize('status, body, error, message', [
    (401, {'detail': 'Expired token.'}, RunConfigError, 'resume the run with a new'),
    (403, {'detail': 'no access'}, RunConfigError, 'no access'),
    (400, {'detail': 'Limit of unpublished uploads exceeded for user.'},
     RunConfigError, 'Limit of unpublished uploads'),
    (400, {'detail': 'The upload is currently blocked by another process.'},
     UploadAPIError, 'blocked'),
    (404, {'detail': 'Not Found'}, RunConfigError, 'nomad_api_url'),
    (429, {}, UploadAPIError, '429'),
    (500, b'oops', UploadAPIError, '500'),
    (503, b'', UploadAPIError, '503'),
    (200, b'<html>the GUI</html>', RunConfigError, 'nomad_api_url'),
])
def test_what_is_worth_a_retry(api, status, body, error, message):
    api.answers[('POST', '/api/v1/uploads')] = (status, body, {})
    with pytest.raises(error, match=message) as e:
        api.client.create(TOKEN, 'svc', NAME)
    assert PAT not in str(e.value)


def test_the_pat_is_not_sent_on_to_another_address(api):
    api.answers[('GET', '/api/v1/uploads')] = (
        307, b'', {'Location': api.url + '/elsewhere'})
    with pytest.raises(RunConfigError, match='nomad_api_url'):
        api.client.create(TOKEN, 'svc', NAME)
    assert [c.path for c in api.calls] == ['/api/v1/uploads']


def test_a_netrc_does_not_replace_the_pat(api, tmp_path, monkeypatch):
    netrc = tmp_path / 'netrc'
    netrc.write_text('machine 127.0.0.1 login someone password else')
    netrc.chmod(0o600)
    monkeypatch.setenv('NETRC', str(netrc))
    api.client.create(TOKEN, 'svc', NAME)
    assert {c.token for c in api.calls} == {f'Bearer {PAT}'}


def test_addresses_that_do_not_answer():
    with pytest.raises(UploadAPIError, match='nomad_api_url'):
        NomadUploads('http://127.0.0.1:9/api/v1').create(TOKEN, 'svc', NAME)
    with pytest.raises(RunConfigError, match='nomad_api_url'):
        NomadUploads('app:8000/api/v1').create(TOKEN, 'svc', NAME)


def test_the_address_is_this_installations_unless_configured(monkeypatch):
    from nomad.config import config

    from nomad_materials.actions.materials import MaterialsActionEntryPoint
    from nomad_materials.actions.materials import activities as A

    monkeypatch.setattr(A, 'UPLOADS', None)
    ep = MaterialsActionEntryPoint(name='x')
    assert A._uploads(ep).api_url == f'{config.api_url()}/v1'
    ep = MaterialsActionEntryPoint(name='x', nomad_api_url='http://app:8000/n/api/v1/')
    assert A._uploads(ep).api_url == 'http://app:8000/n/api/v1'
