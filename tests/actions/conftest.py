"""Shared fakes for the action tests: the environment of the activities
(options, directories, client, MBTR, uploads) without NOMAD's services."""

from pathlib import Path

import pytest

pytest.importorskip('temporalio')
pytest.importorskip('nomad')
pytest.importorskip('matid')
from nomad_fakes import FakeCalc, FakeClient  # noqa: E402

from nomad_materials.actions.materials import activities as A  # noqa: E402
from nomad_materials.actions.materials.uploads import UploadState  # noqa: E402
from nomad_materials.data_processing.materials_db import mbtr as M  # noqa: E402


class FakeUploads:
    """Upload backend: processing finishes after ``polls`` status calls."""

    def __init__(self, polls=0, failing=()):
        self.uploads, self.created, self.processed, self.polls = {}, [], [], polls
        self.failing = set(failing)  # mainfiles NOMAD fails to process

    def state(self, upload_id):
        u = self.uploads.get(upload_id)
        if u is None:
            return UploadState(exists=False)
        if u['processing'] and u['polls'] <= 0:
            u.update(processing=False, status='SUCCESS')
        u['polls'] -= 1
        return UploadState(
            n_failed=0 if u['processing'] else len(self.failed_entries(upload_id)),
            exists=True,
            processing=u['processing'],
            status=u['status'],
            n_entries=u['n'],
            n_processed=0 if u['processing'] else u['n'],
        )

    def failed_entries(self, upload_id):
        files = self.uploads[upload_id].get('files', [])
        return [
            {
                'entry_id': f'E-{f}',
                'mainfile': f,
                'errors': ['MaterialsEntry.normalize: no formula'],
            }
            for f in files
            if f in self.failing
        ]

    def create(self, upload_id, user_id, name):
        self.created.append(upload_id)
        self.uploads[upload_id] = {
            'user': user_id,
            'processing': False,
            'status': 'READY',
            'n': 0,
            'polls': 0,
        }

    def add_and_process(self, upload_id, directory):
        self.processed.append(upload_id)
        files = sorted(
            str(p.relative_to(directory))
            for p in Path(directory).glob('*/*.archive.json')
        )
        n = len(files)
        self.uploads[upload_id]['files'] = files
        self.uploads[upload_id].update(
            processing=True, status='PENDING', n=n, polls=self.polls
        )


@pytest.fixture
def env(tmp_path, monkeypatch):
    from nomad_materials.actions.materials import MaterialsActionEntryPoint

    def setup(root, polls=0, **options):
        options = {
            'k': 1,
            'chunk_size': 1,
            'cache_dir': str(root / 'stores'),
            **options,
        }
        ep = MaterialsActionEntryPoint(name='MaterialsAction', **options)
        uploads = FakeUploads(polls)
        monkeypatch.setattr(A, 'load_options', lambda: ep)
        monkeypatch.setattr(A, 'materials_dir', lambda: root / 'materials')
        monkeypatch.setattr(A, 'make_client', lambda ro, cfg, ep: FakeClient())
        monkeypatch.setattr(A, 'MAKE_CALC', FakeCalc)
        monkeypatch.setattr(A, 'UPLOADS', uploads)
        return uploads

    monkeypatch.setattr(M, 'dscribe_version', lambda: 'test')
    return setup
