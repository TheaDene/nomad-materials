"""Shared fakes for the action tests: the environment of the activities
(options, directories, client, MBTR, uploads) without NOMAD's services."""

import zipfile

import pytest

pytest.importorskip('temporalio')
pytest.importorskip('nomad')
pytest.importorskip('matid')
from nomad import utils  # noqa: E402
from nomad_fakes import PAT, FakeCalc, FakeClient  # noqa: E402

from nomad_materials.actions.materials import activities as A  # noqa: E402
from nomad_materials.actions.materials.run_state import (  # noqa: E402
    RunConfigError,
)
from nomad_materials.actions.materials.uploads import UploadState  # noqa: E402
from nomad_materials.data_processing.materials_db import mbtr as M  # noqa: E402


class FakeUploads:
    """Upload backend: an upload holds files (path -> bytes); processing
    finishes after ``polls`` status calls. ``accounts``: whose PATs exist."""

    def __init__(self, polls=0, failing=()):
        self.uploads, self.created, self.processed, self.polls = {}, [], [], polls
        self.accounts = {PAT: 'u1', 'nomad_pat_new': 'u1', 'nomad_pat_other': 'svc'}
        self.min_hours = []          # asked for, per check of a PAT
        self.failing = set(failing)  # mainfiles NOMAD fails to process
        self.fail = False            # NOMAD fails to process the whole upload
        self.ends = 0                # NOMAD's end-of-processing clock

    def account(self, pat, min_hours=0.0):
        self.min_hours.append(min_hours)
        if pat.get_secret_value() not in self.accounts:
            raise RunConfigError('the personal access token (PAT) is not valid')
        return self.accounts[pat.get_secret_value()]

    def state(self, upload_id):
        u = self.uploads.get(upload_id)
        if u is None:
            return UploadState(exists=False)
        if u['processing'] and u['polls'] <= 0:
            self.ends += 1
            u.update(processing=False, complete_epoch=self.ends,
                     status='FAILURE' if self.fail else 'SUCCESS')
        u['polls'] -= 1
        return UploadState(
            n_failed=0 if u['processing'] else len(self.failed_entries(upload_id)),
            exists=True,
            main_author=u['user'],
            published=u['published'],
            processing=u['processing'],
            status=u['status'],
            n_entries=len(u['files']),
            n_processed=0 if u['processing'] else len(u['files']),
            errors=('no space left',) if u['status'] == 'FAILURE' else (),
            complete_epoch=u['complete_epoch'],
        )

    def failed_entries(self, upload_id):
        return [
            {
                'entry_id': utils.generate_entry_id(upload_id, f),
                'mainfile': f,
                'errors': ['MaterialsEntry.normalize: no formula'],
            }
            for f in sorted(self.uploads[upload_id]['files'])
            if f in self.failing
        ]

    def create(self, pat, account_id, name):
        assert self.accounts[pat.get_secret_value()] == account_id
        for upload_id, u in self.uploads.items():
            if (u['name'], u['user']) == (name, account_id):
                return upload_id
        upload_id = f'upload-{len(self.created) + 1}'
        self.created.append(upload_id)
        self.uploads[upload_id] = {
            'user': account_id,
            'name': name,
            'published': False,
            'processing': False,
            'status': 'READY',
            'files': {},
            'polls': 0,
            'complete_epoch': 0.0,
        }
        return upload_id

    def add_and_process(self, pat, upload_id, archive):
        u = self.uploads[upload_id]
        assert self.accounts[pat.get_secret_value()] == u['user']
        with zipfile.ZipFile(archive) as z:
            u['files'].update({n: z.read(n) for n in z.namelist()})
        self.processed.append(upload_id)
        u.update(processing=True, status='PENDING', polls=self.polls)


@pytest.fixture
def env(tmp_path, monkeypatch):
    from nomad_materials.actions.materials import MaterialsActionEntryPoint

    def setup(root, polls=0, **options):
        options = {
            'k': 1,
            'chunk_size': 1,
            'cache_dir': str(root / 'stores'),
            'users': ['u1', 'u2'],  # who may run the action
            **options,
        }
        ep = MaterialsActionEntryPoint(name='MaterialsAction', **options)
        uploads = FakeUploads(polls)
        monkeypatch.setattr(A, 'load_options', lambda: ep)
        monkeypatch.setattr(A, 'materials_dir', lambda: root / 'materials')
        monkeypatch.setattr(A, 'make_client', lambda ro, cfg, ep: FakeClient())
        monkeypatch.setattr(A, 'MAKE_CALC', FakeCalc)
        monkeypatch.setattr(A, 'UPLOADS', uploads)
        monkeypatch.setattr(A, '_action_running', lambda workflow_id: False)
        return uploads

    monkeypatch.setattr(M, 'dscribe_version', lambda: 'test')
    return setup
